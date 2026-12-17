"""Opt-in migration/row-lock tests, restricted to the disposable local DB.

ML_RESCORE_TEST_PG_DSN=postgresql+psycopg://rescore_test:rescore_test@127.0.0.1:55439/rescore_test
"""
import os
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker
from test_rescoring import KEY, RescoringTests

from learnguard_backend.db.entities import Base


@unittest.skipUnless(os.getenv('ML_RESCORE_TEST_PG_DSN'), 'disposable PostgreSQL not requested')
class PostgreSQLRescoringTests(RescoringTests):
    @classmethod
    def setUpClass(cls):
        dsn = os.environ['ML_RESCORE_TEST_PG_DSN']
        url = make_url(dsn)
        if (url.host, url.port, url.database, url.username) != ('127.0.0.1', 55439, 'rescore_test', 'rescore_test'):
            raise RuntimeError('Only the disposable local rescore_test database is allowed')
        cls.engine = create_engine(dsn)
        # Schema owner supplies this one table; Alembic owns all the others.
        Base.metadata.tables['ml_predictions'].create(cls.engine, checkfirst=True)
        root = Path(__file__).resolve().parents[1]
        subprocess.run([str(root / '.venv/bin/alembic'), 'upgrade', 'head'], cwd=root,
            env={**os.environ, 'DATABASE_URL': dsn}, check=True, capture_output=True, timeout=30)
        cls.pg_factory = sessionmaker(bind=cls.engine, expire_on_commit=False)

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
        tables = ', '.join(Base.metadata.tables)
        with self.engine.begin() as connection:
            connection.execute(text(f'TRUNCATE {tables} RESTART IDENTITY CASCADE'))
        patcher = patch('test_rescoring._sqlite_factory', return_value=self.pg_factory)
        patcher.start(); self.addCleanup(patcher.stop)
        super().setUp()

    def test_parallel_confirmations_do_not_overwrite(self):
        a = self.service.preview(KEY, self.actor)
        b = self.service.preview(KEY, self.actor)
        def confirm(job):
            try:
                self.service.confirm(KEY, job['request_id'], self.actor)
                return 200
            except HTTPException as exc:
                return exc.status_code
        with ThreadPoolExecutor(max_workers=2) as pool:
            statuses = list(pool.map(confirm, (a, b)))
        self.assertEqual(sorted(statuses), [200, 409])
        self.assertEqual(len(self.service.history(KEY)), 1)

    def test_parallel_retry_is_idempotent(self):
        job = self.service.preview(KEY, self.actor)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.service.confirm(KEY, job['request_id'], self.actor), range(2)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(len(self.service.history(KEY)), 1)
