"""Client catalog integration: Stable catalogs and the lazer safety gate."""

import unittest

from desktop import training_library as tl
try:
    from tests.test_training_library import LibraryFixtureCase
except ImportError:
    from test_training_library import LibraryFixtureCase


class ClientCatalogTests(LibraryFixtureCase):
    def test_stable_root_and_songs_resolve_the_same_collection(self):
        maps = self.scan()
        self.write_collection_db(maps)
        before = self.snapshot()
        for source in (self.root, self.songs):
            catalog = tl.scan_library(source)
            self.assertEqual(len(catalog.maps), 3)
            self.assertEqual(len(catalog.collections), 3)
            favourites = catalog.collections[0]
            self.assertEqual({item.version for item in favourites.maps}, {"Insane", "Extreme"})
            self.assertEqual(favourites.missing_hashes, ("deadbeef" * 4,))
        self.assertEqual(self.snapshot(), before)

    def test_lazer_catalog_scan_fails_cleanly_on_invalid_database_without_mutation(self):
        lazer = self.root / "lazer"
        (lazer / "files").mkdir(parents=True)
        (lazer / "client.realm").write_bytes(b"corrupt realm fixture")
        before = self.snapshot()

        with self.assertRaises(tl.LibraryError):
            tl.scan_library(lazer, "lazer")

        self.assertEqual(self.snapshot(), before)

    def test_cancelled_scan_cannot_return_partial_selection(self):
        with self.assertRaises(tl.ScanCancelled):
            tl.scan_library(self.root, cancel=lambda: True)


if __name__ == "__main__":
    unittest.main()
