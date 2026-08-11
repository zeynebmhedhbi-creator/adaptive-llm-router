from core.database import _get_session_factory, init_db
from sqlalchemy import text
init_db()
db = _get_session_factory()()
rows = db.execute(text('''
    SELECT name, quality, cost_per_1k_usd, avg_latency_s, availability, domain
    FROM model_registry
    WHERE availability = 'online'
      AND (name ILIKE '%code%' OR name ILIKE '%coder%' OR domain ILIKE '%code%')
    ORDER BY avg_latency_s ASC
''')).fetchall()
for r in rows:
    print(f'{r.name:55s} quality={r.quality:.3f}  cost_per_1k_usd={r.cost_per_1k_usd:.6f}  latence={r.avg_latency_s:.2f}s')
db.close()
