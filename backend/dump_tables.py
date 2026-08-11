from core.database import _get_session_factory, init_db
from sqlalchemy import text
init_db()
db = _get_session_factory()()
print("=== model_registry ===")
for row in db.execute(text("SELECT * FROM model_registry")):
    print(dict(row._mapping))
print()
print("=== history_scores ===")
for row in db.execute(text("SELECT * FROM history_scores")):
    print(dict(row._mapping))
print()
print("=== decisions (50 dernières) ===")
for row in db.execute(text("SELECT * FROM decisions ORDER BY timestamp DESC LIMIT 50")):
    print(dict(row._mapping))
db.close()
