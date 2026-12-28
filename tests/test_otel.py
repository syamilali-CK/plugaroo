"""Sending traces to an OpenTelemetry backend."""

import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from framework import otel
from test_framework import call
from test_protection import CARD, Base, Note, sort_it


class OtelTest(Base):
    def setUp(self):
        super().setUp()
        for name in ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_HEADERS"):
            os.environ.pop(name, None)  # Base restores the environment afterwards
        otel._tracer.cache_clear()
        self.addCleanup(otel._tracer.cache_clear)

    def capture(self):
        """Send spans to memory instead of a backend."""
        exporter, provider = InMemorySpanExporter(), TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        target = patch.object(otel, "_tracer", lambda: provider.get_tracer("test"))
        target.start()
        self.addCleanup(target.stop)
        return exporter

    def test_off_unless_an_endpoint_is_set(self):
        self.assertIsNone(otel._tracer())
        self.assertEqual("Hi", self.agent("Hi").chat("hello").text)  # and nothing breaks

    def test_spans_follow_the_genai_names(self):
        exporter = self.capture()
        agent = self.agent([call("sort_it", {"text": f"card {CARD}"})], "Sorted.", tools=[sort_it])
        reply = agent.chat("help")
        spans = {s.name: s for s in exporter.get_finished_spans()}
        self.assertEqual({"invoke_agent test", "chat test", "execute_tool sort_it"}, set(spans))
        root, model, tool = spans["invoke_agent test"], spans["chat test"], spans["execute_tool sort_it"]
        self.assertIsNone(root.parent)
        self.assertEqual({root.context.span_id}, {model.parent.span_id, tool.parent.span_id})
        self.assertEqual(1, len({s.context.trace_id for s in spans.values()}))

        a = model.attributes
        self.assertEqual(("chat", "test", "aws.bedrock", "generation"),
                         (a["gen_ai.operation.name"], a["gen_ai.response.model"], a["gen_ai.provider.name"],
                          a["langfuse.observation.type"]))
        self.assertEqual((15, 5), (a["gen_ai.usage.input_tokens"],  # 10 new + 5 cached, per fake call
                                   a["gen_ai.usage.cache_read.input_tokens"]))
        self.assertGreater(a["gen_ai.usage.output_tokens"], 0)
        self.assertEqual(agent.history.id, root.attributes["gen_ai.conversation.id"])
        self.assertEqual(reply.trace_id, root.attributes["app.trace_id"])  # the same message in show_trace.py
        self.assertEqual(("help", "Sorted."), (root.attributes["langfuse.trace.input"],
                                               root.attributes["langfuse.trace.output"]))
        self.assertEqual("sort_it", tool.attributes["gen_ai.tool.name"])
        self.assertNotIn(CARD, tool.attributes["langfuse.observation.input"])  # masked before it leaves
        self.assertIn("ending 4242", tool.attributes["langfuse.observation.input"])

    def test_errors_are_marked(self):
        exporter = self.capture()
        with self.assertRaises(Exception):
            self.agent(500).chat("hello")
        statuses = {s.name: s.status.status_code for s in exporter.get_finished_spans()}
        self.assertEqual(StatusCode.ERROR, statuses["invoke_agent test"])

    def test_sent_over_otlp_http(self):
        received = []

        class Collector(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                received.append((self.path, self.headers.get("Authorization"), body))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Collector)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}/api/public/otel"
        os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = "Authorization=Basic dGVzdA=="

        self.agent("Hi").chat("hello")
        otel.flush()
        self.addCleanup(otel._provider.shutdown)
        path, auth, body = received[0]
        self.assertEqual(("/api/public/otel/v1/traces", "Basic dGVzdA=="), (path, auth))
        request = ExportTraceServiceRequest.FromString(body)
        resource = request.resource_spans[0]
        names = {s.name for scope in resource.scope_spans for s in scope.spans}
        self.assertEqual({"invoke_agent test", "chat test"}, names)
        service = {a.key: a.value.string_value for a in resource.resource.attributes}["service.name"]
        self.assertEqual("agents", service)


if __name__ == "__main__":
    unittest.main()
