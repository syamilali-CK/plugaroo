"""Show the task lists of every manager agent.  Usage: python show_tasks.py"""

from itertools import groupby

from framework.tasks import find_tasks

if __name__ == "__main__":
    for conversation_id, rows in groupby(find_tasks(), key=lambda t: t["conversation_id"]):
        print(f"Chat {conversation_id}")
        for owner, owned in groupby(sorted(rows, key=lambda t: t["owner"]), key=lambda t: t["owner"]):
            print(f"  {owner}'s list:")
            for t in owned:
                note = f": {t['note']}" if t["note"] else ""
                print(f"    #{t['id']:<4} {t['status']:<6}  {t['assignee']:<9}  {t['title']}{note}")
        print()
