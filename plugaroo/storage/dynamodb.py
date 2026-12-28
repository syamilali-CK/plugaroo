"""Tables in Amazon DynamoDB: AGENT_DATABASE_URL=dynamodb://REGION/PREFIX (or dynamodb:///PREFIX to
use AWS_REGION). Credentials come from the usual AWS chain (role, profile, environment).

Each store gets a table PREFIX_<name> (on-demand billing), created on first use if missing (needs
dynamodb:CreateTable; or create them yourself with the layout in _create). The record key is the
table key, and each field in Schema.indexes gets a global secondary index `by_<field>`.

DynamoDB items are capped at 400 KB, while a long chat or a PDF can be bigger. A text field over
BIG bytes is kept in PREFIX_parts as numbered pieces, and the item keeps only `<field>__parts`.
Changing a record writes the new pieces first and swaps the pointer in one conditional update,
so readers never see half a value. Numbered records count in PREFIX_counters.

Finding by a key or an indexed field is a query; anything else (purge, listing traces) scans the
table. AGENT_DYNAMODB_ENDPOINT points at another endpoint, such as DynamoDB Local for tests.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterator
from secrets import token_hex
from urllib.parse import urlparse

from . import ADDED, Schema, Table, Where

BIG = 50_000  # bytes: a text field bigger than this goes to the parts table
PIECE = 90_000  # characters per piece (under 400 KB even if every character takes 4 bytes)
_clients: dict[tuple, object] = {}
_ready: set[str] = set()
_guard = threading.Lock()


def _client(region: str | None):
    try:
        import boto3
    except ImportError:
        raise ImportError('DynamoDB storage needs boto3: pip install boto3') from None
    endpoint = os.getenv("AGENT_DYNAMODB_ENDPOINT") or None
    key = (region, endpoint)
    with _guard:
        if key not in _clients:
            _clients[key] = boto3.client("dynamodb", region_name=region or os.getenv("AWS_REGION"),
                                         endpoint_url=endpoint)
        return _clients[key]


def _parts_marker(field: str) -> str:
    return f"{field}__parts"


class DynamoTable(Table):
    def __init__(self, schema: Schema, url: str, namespace: str):
        super().__init__(schema)
        parsed = urlparse(url)
        prefix = parsed.path.strip("/") or "plugaroo"
        base = prefix if namespace == "public" else f"{prefix}_{namespace}"
        self.client = _client(parsed.netloc or None)
        self.name, self.parts, self.counters = f"{base}_{schema.name}", f"{base}_parts", f"{base}_counters"
        self.hash = schema.key[0]
        self.range = schema.key[1] if len(schema.key) > 1 else None
        self._create(self.name, [(self.hash, schema.fields[self.hash])]
                     + ([(self.range, schema.fields[self.range])] if self.range else []),
                     [(f, schema.fields[f]) for f in schema.indexes])
        self._create(self.parts, [("part", str), ("n", int)], [])
        if schema.numbered:
            self._create(self.counters, [("name", str)], [])

    # --- Tables ----------------------------------------------------------------------------------

    def _create(self, name: str, key: list[tuple[str, type]], indexes: list[tuple[str, type]]) -> None:
        if name in _ready:
            return
        kind = lambda t: "S" if t is str else "N"  # noqa: E731
        try:
            self.client.describe_table(TableName=name)
        except self.client.exceptions.ResourceNotFoundException:
            attributes = {f: kind(t) for f, t in key + indexes}
            spec = dict(
                TableName=name, BillingMode="PAY_PER_REQUEST",
                AttributeDefinitions=[{"AttributeName": f, "AttributeType": k} for f, k in attributes.items()],
                KeySchema=[{"AttributeName": f, "KeyType": "HASH" if i == 0 else "RANGE"} for i, (f, _) in enumerate(key)])
            if indexes:
                spec["GlobalSecondaryIndexes"] = [
                    {"IndexName": f"by_{f}", "KeySchema": [{"AttributeName": f, "KeyType": "HASH"}],
                     "Projection": {"ProjectionType": "ALL"}} for f, _ in indexes]
            try:
                self.client.create_table(**spec)
            except self.client.exceptions.ResourceInUseException:
                pass  # another server is creating it
            self.client.get_waiter("table_exists").wait(TableName=name, WaiterConfig={"Delay": 1, "MaxAttempts": 120})
        _ready.add(name)

    # --- Values ----------------------------------------------------------------------------------

    def _value(self, field: str, value) -> dict:
        return {"S": value} if self.schema.fields[field] is str else {"N": repr(value)}

    def _read(self, item: dict) -> dict:
        record = {}
        for field, kind in self.schema.fields.items():
            marker = item.get(_parts_marker(field))
            if marker:
                record[field] = self._load_parts(marker["S"])
            elif field in item:
                raw = item[field]
                record[field] = raw["S"] if "S" in raw else (int(raw["N"]) if kind is int else float(raw["N"]))
            else:
                record[field] = None
        return record

    def _key(self, record: dict) -> dict:
        return {f: self._value(f, record[f]) for f in self.schema.key}

    def _save_parts(self, text: str) -> str:
        part, pieces = token_hex(8), [text[i:i + PIECE] for i in range(0, len(text), PIECE)] or [""]
        for n, piece in enumerate(pieces):
            self.client.put_item(TableName=self.parts, Item={"part": {"S": part}, "n": {"N": str(n)}, "data": {"S": piece}})
        return f"{part}:{len(pieces)}"

    def _load_parts(self, marker: str) -> str:
        part = marker.split(":")[0]
        pieces = self._query_all(TableName=self.parts, ConsistentRead=True, KeyConditionExpression="part = :p",
                                 ExpressionAttributeValues={":p": {"S": part}})
        return "".join(p["data"]["S"] for p in sorted(pieces, key=lambda p: int(p["n"]["N"])))

    def _drop_parts(self, item: dict | None) -> None:
        for name, value in (item or {}).items():
            if name.endswith("__parts"):
                part, count = value["S"].split(":")
                for n in range(int(count)):
                    self.client.delete_item(TableName=self.parts, Key={"part": {"S": part}, "n": {"N": str(n)}})

    def _query_all(self, method: str = "query", **request) -> list[dict]:
        items = []
        while True:
            page = getattr(self.client, method)(**request)
            items += page.get("Items", [])
            if "LastEvaluatedKey" not in page:
                return items
            request["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    # --- Conditions ------------------------------------------------------------------------------

    class _Expr:
        def __init__(self):
            self.names, self.values = {}, {}

        def name(self, field: str) -> str:
            alias = f"#n{len(self.names)}"
            self.names[alias] = field
            return alias

        def value(self, v: dict) -> str:
            alias = f":v{len(self.values)}"
            self.values[alias] = v
            return alias

        def request(self) -> dict:
            out = {}
            if self.names:
                out["ExpressionAttributeNames"] = self.names
            if self.values:
                out["ExpressionAttributeValues"] = self.values
            return out

    def _match(self, expr: _Expr, where: Where) -> list[str]:
        return [f"attribute_not_exists({expr.name(f)})" if v is None else f"{expr.name(f)} = {expr.value(self._value(f, v))}"
                for f, v in where.items()]

    # --- The eight operations --------------------------------------------------------------------

    def add(self, record: dict) -> bool:
        item, written = {"_added": {"N": str(time.time_ns())}}, []
        for f, v in record.items():
            if v is None:
                continue
            if isinstance(v, str) and len(v.encode()) > BIG:
                item[_parts_marker(f)] = {"S": self._save_parts(v)}
                written.append(item[_parts_marker(f)])
            else:
                item[f] = self._value(f, v)
        expr = self._Expr()
        try:
            self.client.put_item(TableName=self.name, Item=item,
                                 ConditionExpression=f"attribute_not_exists({expr.name(self.hash)})", **expr.request())
            return True
        except self.client.exceptions.ConditionalCheckFailedException:
            self._drop_parts({f"{i}__parts": m for i, m in enumerate(written)})
            return False

    def add_numbered(self, record: dict) -> int:
        while True:
            got = self.client.update_item(TableName=self.counters, Key={"name": {"S": self.schema.name}},
                                          UpdateExpression="ADD n :one", ExpressionAttributeValues={":one": {"N": "1"}},
                                          ReturnValues="UPDATED_NEW")
            number = int(got["Attributes"]["n"]["N"])
            if self.add({**record, self.hash: number}):
                return number

    def get(self, key: dict) -> dict | None:
        item = self.client.get_item(TableName=self.name, Key=self._key(key), ConsistentRead=True).get("Item")
        return None if item is None else self._read(item)

    def _items(self, where: Where, fields: tuple[str, ...] = ()) -> list[dict]:
        where = dict(where or {})
        expr, request = self._Expr(), {"TableName": self.name}
        method, conditions = "scan", []
        if where.get(self.hash) is not None:
            method = "query"
            keys = [f"{expr.name(self.hash)} = {expr.value(self._value(self.hash, where.pop(self.hash)))}"]
            if self.range and where.get(self.range) is not None:
                keys.append(f"{expr.name(self.range)} = {expr.value(self._value(self.range, where.pop(self.range)))}")
            request.update(KeyConditionExpression=" AND ".join(keys), ConsistentRead=True)
        else:
            index = next((f for f in self.schema.indexes if where.get(f) is not None), None)
            if index:
                method = "query"
                request.update(IndexName=f"by_{index}",
                               KeyConditionExpression=f"{expr.name(index)} = {expr.value(self._value(index, where.pop(index)))}")
            else:
                request["ConsistentRead"] = True
        conditions = self._match(expr, where)
        if conditions:
            request["FilterExpression"] = " AND ".join(conditions)
        if fields:
            wanted = {*fields, *self.schema.key, "_added", *(_parts_marker(f) for f in fields)}
            request["ProjectionExpression"] = ", ".join(expr.name(f) for f in sorted(wanted))
        request.update(expr.request())
        return self._query_all(method, **request)

    def find(self, where: Where | None = None, *, order: tuple[str, ...] = (), newest_first: bool = False,
             limit: int | None = None, fields: tuple[str, ...] = (),
             keep: Callable[[dict], bool] | None = None) -> list[dict]:
        items = self._items(where or {}, fields)
        if order:
            def sort_key(item):
                values = []
                for o in order:
                    raw = item.get(o if o != ADDED else "_added")
                    v = None if raw is None else (raw.get("S") if "S" in raw else float(raw["N"]))
                    values.append((v is not None, v if v is not None else 0))
                return values
            items.sort(key=sort_key, reverse=newest_first)
        found = []
        for item in items:
            record = self._read(item)
            if fields:
                record = {f: record[f] for f in {*fields, *self.schema.key}}
            if keep is None or keep(record):
                found.append(record)
                if limit is not None and len(found) >= limit:
                    break
        return found

    def change(self, key: dict, values: dict, *, only_if: Where | None = None,
               only_if_before: tuple[str, object] | None = None) -> bool:
        expr, sets, removes, written = self._Expr(), [], [], {}
        for f, v in values.items():
            if v is None:
                removes += [expr.name(f), expr.name(_parts_marker(f))]
            elif isinstance(v, str) and len(v.encode()) > BIG:
                written[_parts_marker(f)] = {"S": self._save_parts(v)}
                sets.append(f"{expr.name(_parts_marker(f))} = {expr.value(written[_parts_marker(f)])}")
                removes.append(expr.name(f))
            else:
                sets.append(f"{expr.name(f)} = {expr.value(self._value(f, v))}")
                removes.append(expr.name(_parts_marker(f)))
        conditions = [f"attribute_exists({expr.name(self.hash)})", *self._match(expr, only_if or {})]
        if only_if_before:
            f, v = only_if_before
            conditions.append(f"{expr.name(f)} < {expr.value(self._value(f, v))}")
        update = (f"SET {', '.join(sets)}" if sets else "") + (f" REMOVE {', '.join(removes)}" if removes else "")
        try:
            old = self.client.update_item(TableName=self.name, Key=self._key(key), UpdateExpression=update.strip(),
                                          ConditionExpression=" AND ".join(conditions), ReturnValues="ALL_OLD",
                                          **expr.request()).get("Attributes", {})
        except self.client.exceptions.ConditionalCheckFailedException:
            self._drop_parts(written)
            return False
        self._drop_parts({m: v for m, v in old.items() if m.endswith("__parts") and m[:-7] in values})
        return True

    def _delete(self, item: dict, where: Where) -> bool:
        expr = self._Expr()
        conditions = self._match(expr, {f: v for f, v in where.items() if f not in self.schema.key})
        request = {"ConditionExpression": " AND ".join(conditions), **expr.request()} if conditions else {}
        try:
            old = self.client.delete_item(TableName=self.name, Key={f: item[f] for f in self.schema.key},
                                          ReturnValues="ALL_OLD", **request).get("Attributes")
        except self.client.exceptions.ConditionalCheckFailedException:
            return False
        self._drop_parts(old)
        return old is not None

    def remove(self, where: Where) -> int:
        return sum(self._delete(item, where) for item in self._items(where, tuple(self.schema.key)))

    def remove_before(self, field: str, value: object, *, keep: Where | None = None) -> int:
        expr = self._Expr()
        items = self._query_all("scan", TableName=self.name, ConsistentRead=True,
                                FilterExpression=f"{expr.name(field)} < {expr.value(self._value(field, value))}",
                                **expr.request())
        count = 0
        for item in items:
            record = self._read({k: v for k, v in item.items() if not k.endswith("__parts")})
            if keep and all(record.get(f) == v for f, v in keep.items()):
                continue
            count += self._delete(item, {})
        return count

    def rows(self) -> Iterator[dict]:
        yield from self.find()
