"""Run daily in vault deployments. Never invoked on the stateless frontend."""

from sqlalchemy.orm import Session

from .main import LOCAL_ONLY, engine, purge

if __name__ == "__main__" and not LOCAL_ONLY:
    with Session(engine) as db:
        purge(db)
        db.commit()
