# Releasing

1. Make sure CI on `main` is green and `CHANGELOG.md` has an `## [Unreleased]`
   section describing the release.
2. Set the version and date in `pyproject.toml`, `CITATION.cff` and
   `CHANGELOG.md`:

   ```bash
   python scripts/bump_version.py X.Y.Z
   git diff
   git commit -am "Release X.Y.Z"
   ```

3. Tag and push on the same day (the release workflow checks that
   `date-released` matches the tagged commit):

   ```bash
   git tag -a vX.Y.Z -m "napari-nd2-loader X.Y.Z"
   git push origin main vX.Y.Z
   ```

The Release workflow runs the tests, builds, publishes to PyPI through trusted
publishing and creates the GitHub release. Zenodo archives the release on its
own.

If something fails before the PyPI upload, delete the tag locally and on
GitHub, fix the problem and tag again. If only the GitHub release step fails,
use "Re-run failed jobs", since PyPI will not accept the same version twice.

To rehearse without publishing, run the Release workflow by hand from the
Actions tab. It uploads to TestPyPI.
