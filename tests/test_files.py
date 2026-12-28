"""Files from the customer: images, PDFs and text files, whatever the provider can read."""

import base64
import sys
import types
from unittest.mock import patch

import manage_data
from framework import Agent, AgentConfig, File, Specialist, files
from framework.history import is_note
from test_framework import call
from test_protection import KEY, Base, fake_claude

PNG = File("photo.png", "image/png", b"\x89PNG\r\n\x1a\nfake image bytes")


def pdf(text: str) -> bytes:
    """A one-page PDF with this text (no PDF library needed)."""
    stream = f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
               b"/Resources << /Font << /F1 5 0 R >> >> >>",
               b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)


class FilesTest(Base):
    def blocks(self, request=-1):
        return self.requests[request]["messages"][0]["content"]

    def test_a_model_that_reads_images_gets_the_image(self):
        agent = self.agent("Ouch, the screen is cracked.", store=self.store)
        agent.chat("Here's the damage", files=[PNG])
        text, image = self.blocks()
        self.assertEqual({"type": "text", "text": "Here's the damage"}, text)
        self.assertEqual({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                      "data": base64.b64encode(PNG.data).decode()}}, image)
        # The history keeps a reference, not the file.
        saved = self.store.load(agent.history.id).messages[0]["content"][1]
        self.assertEqual({"type", "file_id", "name", "media_type", "kind"}, set(saved))
        self.assertEqual([("user", "Here's the damage [sent photo.png]"), ("assistant", "Ouch, the screen is cracked.")],
                         list(agent.history.transcript()))
        self.assertFalse(is_note(agent.history.messages[0]))

    def test_pdfs_go_as_documents(self):
        agent = self.agent("Got your invoice.")
        agent.chat("", files=[File("invoice.pdf", "application/pdf", pdf("Order A-1001"))])
        (block,) = self.blocks()
        self.assertEqual(("document", "application/pdf"), (block["type"], block["source"]["media_type"]))

    def test_a_model_that_cant_read_files_gets_text(self):
        agent = self.agent("Thanks.", "Thanks again.", "Noted.")
        agent.provider.reads = frozenset()  # e.g. DeepSeek
        agent.chat("my invoice", files=[File("invoice.pdf", "application/pdf", pdf("Order A-1001 total 59.99"))])
        self.assertIn("Order A-1001 total 59.99", self.blocks()[1]["text"])  # taken out of the PDF by code
        agent.chat("my notes", files=[File("notes.txt", "text/plain", b"Serial number SN-778")])
        self.assertIn("here is its content as text:]\nSerial number SN-778", self.requests[1]["messages"][2]["content"][1]["text"])
        agent.chat("a photo", files=[PNG])  # no file reader: it's told so
        self.assertIn("which you can't open. If you need to know what it shows, ask them",
                      self.requests[2]["messages"][4]["content"][1]["text"])

    def test_a_file_reader_describes_it_once_for_every_agent(self):
        reads = []
        agent = self.agent("Sorry about the screen.")
        agent.provider.reads = frozenset()
        agent.file_reader = Agent("r", "x", client=fake_claude("A phone with a cracked screen, sticker A-1001.",
                                                               log=reads)).provider
        agent.config.file_reader = AgentConfig(model="reader-model")
        agent.chat("look", files=[PNG])
        self.assertIn("A phone with a cracked screen, sticker A-1001.", self.blocks()[1]["text"])
        self.assertEqual("image", reads[0]["messages"][0]["content"][0]["type"])  # the reader got the image
        ref = agent.history.messages[0]["content"][1]
        self.assertEqual("A phone with a cracked screen, sticker A-1001.", files.as_text(ref, None))  # kept
        self.assertEqual(1, len(reads))

    def test_a_reader_that_cant_read_files_fails_at_startup(self):
        with self.assertRaisesRegex(ValueError, "file_reader .*can't read files"):
            with patch("framework.providers.DeepSeek.__init__", lambda self, config, client=None: None):
                self.agent(config=AgentConfig(compact_at=None, file_reader=AgentConfig(provider="deepseek")))

    def test_unsupported_or_too_big_files_are_refused_before_anything_runs(self):
        agent = self.agent()
        with self.assertRaisesRegex(ValueError, "isn't supported"):
            agent.chat("x", files=[File("song.mp3", "audio/mpeg", b"x")])
        with self.assertRaisesRegex(ValueError, "too big"):
            agent.chat("x", files=[File("huge.png", "image/png", b"x" * 6_000_000)])
        self.assertEqual([], agent.history.messages)

    def test_from_path(self):
        path = self.folder / "Notes.MD"
        path.write_text("hello", encoding="utf-8")
        self.assertEqual(("Notes.MD", "text/markdown", "text"), (lambda f: (f.name, f.media_type, f.kind))(File.from_path(path)))

    def test_specialists_get_the_file_once(self):
        seen = []
        module = types.ModuleType(f"fake_support_{id(self)}")
        client = fake_claude("Cracked screen, I see it.", "Still have it.", log=seen)
        module.build = lambda store=None: Agent("support", "Help.", client=client, store=store,
                                                config=AgentConfig(compact_at=None))
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__, None)
        boss = self.agent([call("support", {"request": "Damage?"})], "Support sees a cracked screen.",
                          [call("support", {"request": "Still there?"}, "t2")], "Yes.",
                          name="main", team=[Specialist("support", module.__name__, "Help.")], task_list=False,
                          store=self.store)
        boss.chat("Look at this", files=[PNG])
        boss.chat("And now?")
        first, second = (r["messages"][-1]["content"] for r in seen)
        self.assertEqual("image", first[1]["type"])
        self.assertIn("Customer: Look at this [sent photo.png]", first[0]["text"])
        self.assertIsInstance(second, str)  # not sent again: it has it in its memory
        self.assertEqual("image", seen[1]["messages"][0]["content"][1]["type"])

    def test_files_are_encrypted_and_deleted_with_the_conversation(self):
        self.key(KEY)
        agent = self.agent("Thanks.", store=self.store)
        agent.chat("photo", files=[PNG])
        (data,), = self.raw("files.db", "SELECT data FROM files")
        self.assertTrue(data.startswith("enc1:"))
        self.assertEqual(1, manage_data.delete(agent.history.id)["files"])
        self.assertEqual([], self.raw("files.db", "SELECT id FROM files"))
