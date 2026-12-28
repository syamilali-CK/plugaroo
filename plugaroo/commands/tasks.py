"""Show the task lists of every manager agent.  Usage: plugaroo tasks"""

from itertools import groupby

from plugaroo.tasks import find_tasks

def main() -> None:
    for conversation_id, rows in groupby(find_tasks(), key=lambda t: t["conversation_id"]):
        print(f"Chat {conversation_id}")
        for owner, owned in groupby(sorted(rows, key=lambda t: t["owner"]), key=lambda t: t["owner"]):
            print(f"  {owner}'s list:")
            for t in owned:
                note = f": {t['note']}" if t["note"] else ""
                print(f"    #{t['id']:<4} {t['status']:<6}  {t['assignee']:<9}  {t['title']}{note}")
        print()
