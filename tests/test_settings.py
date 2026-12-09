import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from knowledge.core import settings as configuration


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.env_file = Path(self.directory.name) / "project.env"
        self.env_file.write_text(
            "OPENAI_API_KEY=project-test-key\n"
            "CHUNKS_COLLECTION=project_chunks\n"
            "ITEM_NAME_COLLECTION=project_names\n", encoding="utf-8")

    def test_project_file_wins_over_dependency_injected_environment(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "legacy-test-key",
                                     "CHUNKS_COLLECTION": "legacy_chunks",
                                     "ITEM_NAME_COLLECTION": "legacy_names"}):
            result = configuration.Settings(_env_file=self.env_file)
        self.assertEqual(result.openai_api_key.get_secret_value(), "project-test-key")
        self.assertEqual((result.chunks_collection, result.item_name_collection),
                         ("project_chunks", "project_names"))

    def test_explicit_arguments_win_and_environment_can_fill_missing_fields(self):
        with patch.dict(os.environ, {"CHUNKS_COLLECTION": "environment_chunks", "QUERY_TIMEOUT": "12"}):
            result = configuration.Settings(_env_file=self.env_file, chunks_collection="argument_chunks")
            without_file = configuration.Settings(_env_file=None)
        self.assertEqual(result.chunks_collection, "argument_chunks")
        self.assertEqual(result.query_timeout, 12)
        self.assertEqual(without_file.chunks_collection, "environment_chunks")

    def test_legacy_helpers_load_exact_project_path_from_another_working_directory(self):
        other = Path(self.directory.name) / "other"
        other.mkdir()
        (other / ".env").write_text("CHUNKS_COLLECTION=wrong_working_directory\n", encoding="utf-8")
        previous = Path.cwd()
        with patch.dict(os.environ, {"CHUNKS_COLLECTION": "legacy_chunks"}), \
             patch.object(configuration, "ENV_FILE", self.env_file):
            try:
                os.chdir(other)
                configuration.load_project_env()
                self.assertEqual(os.environ["CHUNKS_COLLECTION"], "project_chunks")
            finally:
                os.chdir(previous)

    def test_service_configuration_is_loaded_once_per_process(self):
        configuration.get_settings.cache_clear()
        self.addCleanup(configuration.get_settings.cache_clear)
        with patch.object(configuration, "load_project_env") as load, \
             patch.object(configuration, "Settings") as create:
            first = configuration.get_settings()
            second = configuration.get_settings()
        self.assertIs(first, second)
        load.assert_called_once()
        create.assert_called_once()
