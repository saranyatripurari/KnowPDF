"""Verify server startup does not wait for MongoDB connectivity."""

import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import FastAPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import main


class StartupTests(unittest.TestCase):
    def test_lifespan_does_not_connect_to_mongodb(self):
        database_manager = Mock()

        async def run_lifespan():
            async with main.lifespan(FastAPI()):
                database_manager.connect.assert_not_called()

        with patch("app.main.get_db_manager", return_value=database_manager):
            asyncio.run(run_lifespan())

        database_manager.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
