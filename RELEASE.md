# Releasing napari-nd2-loader

Everything here has been built and tested. Nothing has been fired.

The shape of a release: you run one script, commit, and push a tag. The workflow
does the rest, and stops at the first thing that disagrees.

---

## The repository and remote setup

This repository is published under `N-Friederich/napari-nd2-loader` (renamed
from `napari-nd2` before release because `napari-nd2` is taken on PyPI).

If you rename the existing GitHub repository from `napari-nd2` to
`napari-nd2-loader`, update your local remote URL; if you create a fresh
repository under `napari-nd2-loader`, note that environments, Trusted
Publishers, Codecov, and Zenodo are all keyed to the repository name:

- **Rename the GitHub repository first** (or create a fresh
  `N-Friederich/napari-nd2-loader` repository) before pushing, because PyPI
  Trusted Publishing and the pinned `raw.githubusercontent.com` asset URLs both
  bind to `N-Friederich/napari-nd2-loader`.
- **The two environments**, `pypi` and `testpypi`, are per-repository. Creating
  them upfront lets you attach deployment rules (otherwise GitHub auto-creates
  an empty environment on first workflow run); the environment names in
  `release.yml` must match the Trusted Publisher registrations or PyPI rejects
  the upload.
- **The PyPI and TestPyPI trusted publishers** must name `napari-nd2-loader` as
  both project name and repository name, workflow `release.yml`, and
  environment `pypi` / `testpypi`.
- **Codecov** installs per repository. Install the app on `napari-nd2-loader`
  and add `CODECOV_TOKEN`. Until then the badge reads "unknown" and CI stays
  green, which is the designed behaviour, not a failure.
- **The Zenodo switch** is per repository. Turn it on for `napari-nd2-loader`
  only immediately before pushing the release tag.

### The order before tagging

1. Complete local CI replay and review on local `main` before pushing (private
   repositories without paid Actions minutes cannot run GitHub Actions until
   public).
2. Rename the GitHub repository to `N-Friederich/napari-nd2-loader`, point
   `origin` at `https://github.com/N-Friederich/napari-nd2-loader.git`, and
   make the repository public.
3. Push `main` (nothing tagged yet) and **wait for the first CI run to go green
   on all 14 jobs** (`lint`, `build`, and 12 `test` matrix cells covering napari
   0.7.0, 0.8.0, 0.9.0, 0.10.0, latest, Python 3.11-3.14, PySide6, macOS,
   Windows, and Linux Xvfb real-display drop). Fix any red job in a new commit
   on `main` before tagging.
4. Configure the GitHub environments and PyPI/TestPyPI Trusted Publishers,
   rehearse on TestPyPI (verify `build` and `testpypi` both succeed), then run
   "The order, for the first release" below.

### Pointing `origin` at `napari-nd2-loader`

```bash
# If origin already exists (e.g. pointing at the old name):
git remote set-url origin https://github.com/N-Friederich/napari-nd2-loader.git
# Or on a fresh clone with no remote:
# git remote add origin https://github.com/N-Friederich/napari-nd2-loader.git
git push -u origin main
```

That is the whole of it. No tag, no force, no other branch.

---

## One-time setup, and only you can do these

### 1. Make the repository public

It is private today. Three things depend on this and none can be worked around:

- **Zenodo cannot archive a private repository.** "Zenodo can only access public
  repositories, so make sure the repository you want to archive is public."
- napari-hub links to the source repository.
- The CI badge and the demo GIF in the README return 404 for anonymous readers
  while the repo is private, and that README becomes the PyPI description page
  the moment you upload. A broken image there is worse than no image.

### 2. Register the trusted publisher on PyPI

Prerequisites, both of which are enforced by the form itself: **two-factor
authentication enabled**, and a **verified primary email**. Without them the
"Add" button is rendered disabled with no explanation.

`napari-nd2-loader` does not exist on PyPI yet, so this is the *pending publisher*
path: the account sidebar, not a project page, because there is no project.

Go to <https://pypi.org/manage/account/publishing/> and fill in the GitHub
Actions form:

| Field | Value |
|---|---|
| PyPI Project Name | `napari-nd2-loader` |
| Owner | `N-Friederich` |
| Repository name | `napari-nd2-loader` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

Two things that catch people:

- **Workflow name is a bare filename.** `release.yml`, not
  `.github/workflows/release.yml`. PyPI rejects anything containing a path.
- **A pending publisher does not reserve the name.** PyPI says so on the form:
  it "does not create a project or reserve a project's name until it is actually
  used to publish", and if someone else registers `napari-nd2-loader` first, your
  pending publisher is invalidated. The name `napari-nd2-loader` was verified
  free on PyPI and TestPyPI on 2026-11-24 (the JSON API returns 404 on both
  indexes. The HTML project page is behind a bot challenge and answers 200 for
  *every* name, so do not check it that way).

On the first successful publish it converts to a normal publisher and moves to
<https://pypi.org/manage/project/napari-nd2-loader/settings/publishing/>. Nothing
further to configure.

### 3. Register the TestPyPI publisher

TestPyPI is a **separate service with a separate account**: your pypi.org login
does not work there. Register at <https://test.pypi.org/account/register/>, then
repeat step 2 at <https://test.pypi.org/manage/account/publishing/> with
**Environment name `testpypi`**. Everything else is identical.

The environment names are not decoration: `release.yml` sets
`environment: pypi` and `environment: testpypi`, and the registration must match
or the upload is rejected.

### 4. Create the two GitHub environments

Repository **Settings → Environments**, one named `pypi` and one named
`testpypi`. They can be empty, with no secrets and no variables. Trusted Publishing
needs no token at all. The upload authenticates with a short-lived OIDC token.

### 5. Decide on ORCIDs

Optional. Four authors already carry active `orcid:` entries in `CITATION.cff`,
and the remaining author has a commented-out placeholder line. Uncomment and
fill in the real identifier if available, or leave it commented out. Do not put
zeros there: a zeroed ORCID passes every validator and travels into the Zenodo
record looking real.

### 6. Codecov, for the coverage badge

The README carries a Codecov badge and `ci.yml` uploads to it, but the upload is
deliberately non-fatal (`fail_ci_if_error: false`), so until this is done CI stays
green and the badge reads "unknown". Nothing breaks. The badge is just empty.

1. Do this after step 1, once the repository is public. Codecov handles private
   repositories too, but the badge is served publicly and there is no reason to
   have it before there is anyone to show it to.
2. <https://app.codecov.io> → **Log in with GitHub** and authorize.
3. Install the Codecov GitHub App when prompted, at <https://github.com/apps/codecov>
   → account `N-Friederich` → **Only select repositories** → `napari-nd2-loader` →
   **Install**.
4. In Codecov, open `napari-nd2-loader` (it lists as not yet configured) → **Configure**,
   and copy the **repository upload token**. It is also under the repository's
   **Settings → General** in Codecov.
5. On GitHub: **Settings → Secrets and variables → Actions → New repository
   secret**. The name must be exactly `CODECOV_TOKEN`, because `ci.yml` reads
   `secrets.CODECOV_TOKEN`, and a near miss fails silently, because a missing
   secret is an empty string and the step is set not to fail the run.
6. Re-run CI, or push. One matrix cell uploads: Ubuntu, Python 3.12, current
   napari, PySide6. The step prints a result URL, and the badge turns from
   "unknown" into a percentage after the first upload lands on `main`.

### 7. Zenodo, but not yet

**Do this immediately before the first real release, not now.** Zenodo archives
every published GitHub release, *including pre-releases*, and a Zenodo record can
never be deleted. See "Zenodo" below for the full sequence.

---

## The order, for the first release

Each step needs the one before it.

1. **Make the repository public.** Until then `raw.githubusercontent.com`
   answers 404 for the README's images and Zenodo cannot see the repository.
2. **Push `main`.** The README points at its media by repository-relative
   path, so github.com renders the three images for anyone who can see the
   repository, and the release build is what turns them into tag-pinned URLs.
   Check it: open the README on github.com and see the GIF and both
   screenshots render.
3. **Register the Trusted Publisher** on PyPI and on TestPyPI, and create the
   two GitHub environments (steps 2 to 4 above). Rehearse with a manual run of
   the Release workflow, which reaches TestPyPI only.
4. **Turn the Zenodo switch on** for this repository, with the sandbox switch
   off, immediately before the tag.
5. **Push the tag.** The workflow pins the README's relative paths to the tag
   before it builds, checks that every one of those tag URLs answers 200 and
   refuses to publish if one does not, uploads to PyPI, and only then creates
   the GitHub release that Zenodo archives.

What the re-pin does, and nothing else: `python scripts/pin_readme_assets.py
--ref v0.1.0` turns every relative path in the README into a tag-pinned URL:
images (`docs/demo.gif`, `docs/screenshot-panel.png`, `docs/screenshot-loaded.png`)
become absolute `raw.githubusercontent.com` URLs so PyPI renders them inline, and
document links (`docs/DETAILS.md`, `docs/SAMPLE_DATA.md`, `docs/GUI_SMOKE_TEST.md`,
`CONTRIBUTING.md`, `CITATION.cff`, and `LICENSE`) become `github.com/.../blob/<ref>/...`
URLs so clicking them on PyPI opens rendered Markdown rather than raw text. Run twice,
it gives the same file as run once, and `tests/test_pin_readme_assets.py` pins that.
The sdist and the wheel built in
that window carry the tag URLs in their `long_description`, and
`scripts/check_long_description.py` refuses the build if any relative path is
left in either, which `twine check` would not notice. The working tree is put
back afterwards and the committed README keeps its relative paths. `--check`
prints the URLs and writes nothing, which is how to see what a run would do.

---

## Release day

**Step 1. Set the version everywhere.**

```bash
python scripts/bump_version.py 0.1.0
```

That sets `project.version` in `pyproject.toml`, `version` and `date-released`
in `CITATION.cff`, and turns the CHANGELOG's `## [0.1.0] - unreleased` heading
into `## [0.1.0] - <today>`, then prints the diff and stops. It commits nothing.
Read the diff.

**Step 2. Commit, tag, push.**

```bash
git commit -am "Release 0.1.0"
git tag -a v0.1.0 -m "napari-nd2-loader 0.1.0"
git push origin main v0.1.0
```

That is the whole release. The tag starts the workflow, which runs `guard`, then
`ci` and `build` in parallel, then `pypi`, and finally `github-release`, stopping
at the first failure:

1. **guard**: the tag, `pyproject.toml` and `CITATION.cff` must all say the same
   version. `date-released` must equal the tagged commit's date.
   `CHANGELOG.md` must have a dated `## [0.1.0] - YYYY-MM-DD` section.
   `CITATION.cff` must validate as CFF 1.2.0, and no active line in
   `pyproject.toml`, `CITATION.cff`, `CHANGELOG.md` or `README.md` may contain
   placeholders (`XXXXXXX`, zeroed ORCID, `TBD`/`TODO`). Every failure names the
   file to fix.
2. **ci** and **build** (in parallel after `guard`):
   - **ci** (tag push only): runs the full `.github/workflows/ci.yml` workflow via
     `workflow_call` (with `skip_build: true`) so no tag can publish untested code.
   - **build**: sdist and wheel, `twine check --strict`, `check-manifest`, install
     the wheel into a clean venv, confirm `napari.yaml` and the `napari.manifest`
     entry point are in *both* distributions, import both entry paths, `npe2
     validate`, and `npe2 list` showing the plugin.
3. **pypi**: Trusted Publishing upload (gated on both `build` and `ci`). No
   token anywhere.
4. **github-release**: only after PyPI succeeded. Creates the release with this
   version's CHANGELOG section as the body and the sdist and wheel attached.

The order of 3 and 4 is deliberate. Zenodo archives on the GitHub release event, and
a Zenodo record cannot be deleted, so the release must not exist if PyPI failed.
`github-release` names `pypi` in its `needs` and its condition tests nothing
about job status, which is what makes a failed, skipped or cancelled `pypi` skip
it rather than let it through.

**If `github-release` fails after `pypi` succeeded, use "Re-run failed jobs",
never "Re-run all jobs".** Re-running all of them runs `pypi` again, which finds
0.1.0 already on PyPI and fails, and `github-release` is then skipped for the
same reason it is skipped after any other `pypi` failure. That leaves the tag
permanently unreleasable through this workflow, in exactly the half-finished
state the concurrency note above calls worse than a slow release.

**Step 3. Verify.**

```bash
python -m venv /tmp/verify
/tmp/verify/bin/pip install napari-nd2-loader PyQt6 npe2
/tmp/verify/bin/python -c "import napari_nd2_loader; print(napari_nd2_loader.__file__)"
/tmp/verify/bin/npe2 validate napari-nd2-loader
```

### Rehearsing first (recommended, and free)

Actions → **Release** → *Run workflow* on `main`. That path builds, runs every
check above, and publishes to **TestPyPI only**: a tag can never reach TestPyPI
and a manual run can never reach PyPI.

**Run it from `main`, never from a tag.** GitHub's ref picker offers tags as
well as branches, and every publishing gate in the workflow used to read only
`github.ref`, so a run started by hand on `v0.1.0` would have uploaded 0.1.0 to
the real PyPI and created the real release that Zenodo archives, from the button
whose whole purpose is not to. Both jobs now check the event as well, so a hand
started run stops at TestPyPI whatever ref it is given. Run it from `main`
anyway: one of those two is a guard and the other is a habit, and the guard has
never run.

Note also what a rehearsal does NOT check: `guard` is skipped on a manual run
started from a branch, so the version agreement, the `date-released` date, the
CHANGELOG section and the CFF validation are not exercised by a rehearsal. Only
a tag runs those. Then check it installs:

```bash
python -m venv /tmp/rehearse
/tmp/rehearse/bin/pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  napari-nd2-loader
/tmp/rehearse/bin/python -c "import napari_nd2_loader; print(napari_nd2_loader.get_reader('/x.nd2'))"
```

The extra index is needed because TestPyPI does not mirror napari or nd2.

Note that TestPyPI burns version numbers the same way PyPI does. Rehearse with a
version you do not intend to release, or accept that `0.1.0` is spent there.

---

## What happens after, and when

**PyPI** is immediate. The page is live as soon as the upload finishes.
PEP 740 attestations are on by default in `gh-action-pypi-publish` and require
Trusted Publishing, which this uses, so provenance appears automatically at
`https://pypi.org/integrity/napari-nd2-loader/<version>/<filename>/provenance`.

**The in-app plugin manager: about two hours.** napari's plugin manager reads
`api.napari.org/api`, which is npe2api. npe2api re-indexes PyPI on a cron of
`0 */2 * * *`, every two hours, by browsing for the `Framework :: napari`
classifier.

**napari-hub.org: up to about eight hours.** The hub is now the community
`napari/hub-lite` static site, built from npe2api data, and it rebuilds four
times a day (02:20, 08:20, 14:20 and 20:20 UTC). So: two hours to be indexed,
then up to six more for the next site build. Nothing is wrong if the plugin is
not there an hour after release, and there is nothing to submit. The listing is
generated from PyPI metadata, `README.md` and `napari_nd2_loader/napari.yaml`.

**Check on the day it appears:** open <https://napari-hub.org/plugins/napari-nd2-loader>
and confirm the demo GIF renders.

The committed README points at its images with repository-relative paths so
GitHub renders them even while the repository is private. Because PyPI and
napari-hub render the README detached from the repository,
`scripts/pin_readme_assets.py` rewrites every relative image link to an absolute
`raw.githubusercontent.com` URL and every relative document link to a
`github.com/.../blob/...` URL pinned to the release tag immediately before the
build, so a release's description page keeps showing the images and docs that release
shipped with rather than whatever `main` points at later. The release workflow
refuses to publish if any of those tag URLs does not answer 200. Never point
them at a branch to "fix" them.

Three things that silently delist the plugin, worth knowing before a future
cleanup touches them:

- Removing `Framework :: napari` from `pyproject.toml`. npe2api reclassifies a
  package as *withdrawn* when the live PyPI metadata no longer carries it.
- Setting `visibility` in `napari.yaml` to anything but `public`. The indexer
  drops it from the hub *and* the in-app manager, not just from search.
- The one-line summary on the plugin card is the PyPI `Summary` field, i.e.
  `project.description` in `pyproject.toml`. It is not read from `napari.yaml`.

`.napari-hub/config.yml` and `.napari-hub/DESCRIPTION.md` do nothing any more:
neither npe2api nor hub-lite references them. This repository deliberately has
no `.napari-hub/` directory.

---

## Zenodo

### How it actually behaves

- The switch is per-repository, at <https://zenodo.org/account/settings/github/>.
- It fires on a **published GitHub release**. A pushed tag alone does nothing;
  draft releases are filtered out.
- **Pre-releases are *not* skipped.** There is no `prerelease` check in the
  receiver, and a release marked pre-release is archived and gets a permanent DOI
  like any other. Do not publish `rc`/`alpha` releases once the switch is on.
- **A Zenodo record cannot be deleted.** Withdrawal replaces it with a tombstone
  page and the DOI is retained permanently.
- Metadata comes from `CITATION.cff`, and only because there is no
  `.zenodo.json`. If a `.zenodo.json` is ever added, Zenodo ignores
  `CITATION.cff` **entirely**: it is a hard either/or in Zenodo's code, not a
  merge and not a per-field fallback. One file is why this repository has one.
- Zenodo reads only `title`, `abstract`, `authors`, `keywords`, `license` and
  `message` from the CFF. It takes the record's version from the git tag;
  `version` and `date-released` were removed from its CFF schema in 2022. They
  are still in the file for GitHub's cite button, and the guard still checks
  them, but they do not reach Zenodo.
- The **concept DOI**, one identifier that always resolves to the newest
  version, is minted with the first archived release and **cannot be reserved
  in advance** through the GitHub integration. That is why nothing in this
  repository contains a DOI yet.

### Rehearsing on sandbox

`sandbox.zenodo.org` is a separate service: separate registration, separate
token, DOIs under the `10.5072` prefix, and it can be wiped at any time. It has
the same per-repository GitHub integration.

1. Log in to <https://sandbox.zenodo.org/account/settings/github/> and toggle
   `N-Friederich/napari-nd2-loader` on. Confirm the webhook appeared under the repo's
   **Settings → Webhooks**.
2. Actions → **Release** → *Run workflow* on `main`, with **`zenodo_rehearsal`
   ticked**.
   That publishes to TestPyPI and then creates a throwaway release tagged
   `rehearsal-<run_id>`. The tag deliberately does not start with `v`, so it can
   never trigger the real release path. It is a normal release, not a
   pre-release, because Zenodo would archive a pre-release too and marking it
   would only make the rehearsal less like the real thing.
3. Wait a few minutes, then check the sandbox record: title `napari-nd2-loader`, all
   five authors, and the abstract from `CITATION.cff`.
4. Clean up:

   ```bash
   gh release delete rehearsal-<run_id> --cleanup-tag --yes
   ```

5. **Turn the sandbox switch OFF before enabling the production one.** Both are
   independent webhooks on the same repository, and leaving sandbox on means both
   fire on the real release.

### The real thing

Immediately before pushing the release tag:

1. Turn the sandbox switch off.
2. Toggle `N-Friederich/napari-nd2-loader` on at
   <https://zenodo.org/account/settings/github/>.
3. Push the tag. The workflow publishes to PyPI, creates the GitHub release, and
   Zenodo archives it within minutes.

---

## Badges, and what renders when

Moved here from a long HTML comment at the top of README.md, because a public
README should not carry its own release notes.

The seven badges in the README fall into three groups:

- **Renders today:** Ruff and pre-commit. Both are static shields.
- **Renders from the moment the repository is public:** CI and License. Both read
  the GitHub API and 404 while the repository is private.
- **Renders from the moment 0.1.0 is on PyPI:** the PyPI version badge and the
  Python-versions badge. Until the upload they read "package or version not
  found". Codecov reads "unknown" until the first report lands, which is the CI
  run on the first public push.

None of them renders as an *error* in between, so all seven can be committed
before the repository is public.

**The DOI badge is deliberately absent until Zenodo has archived the first
release.** Add this line to the badge block at that point, with the CONCEPT DOI
and not a version DOI, so it keeps resolving to the newest version:

```markdown
[![DOI](https://zenodo.org/badge/DOI/<concept-doi>.svg)](https://doi.org/<concept-doi>)
```

That is step 0 below.

**A napari-hub badge and a download-count badge are deliberately absent.** The
community hub still serves the old shields endpoint -- `api.napari-hub.org/shields/`
answers a valid schemaVersion 1 payload -- but for a plugin it has not indexed it
returns `"message": "unavailable"` in dark red, and indexing takes about two hours
after upload. The README is the PyPI description page from the moment of upload, so
that badge would be broken exactly when the most people are looking at it. Add it in
the week after the release if it is wanted at all.

## After the first release

**Step 0. The concept DOI.** Once the archive appears, take the **concept** DOI
(the one Zenodo describes as representing all versions, not the version-specific
one) and put it in three places on `main`:

- `CITATION.cff`: uncomment the `doi:` field *and* the `identifiers:` block, and
  put the same value in both.
- `README.md`: **add** the DOI badge line to the badge block at the top. It is
  not commented out there and never was. The line to add is the one printed
  under "Badges, and what renders when" above. Nothing else in the README is
  waiting for a DOI: the sample-data attribution and its record link stand on
  their own, and no placeholder DOI is written down anywhere, because a DOI
  that does not exist yet would be someone else's.
- `README.md`: add `doi = {...}` to the BibTeX snippet in the Citing section.

This reaches PyPI and napari-hub with the *next* release, not this one. 0.1.0's
PyPI page will have no DOI badge. That is expected and unavoidable: the DOI does
not exist until after the release that would have carried it.

**Step 1. conda-forge.** The in-app plugin manager defaults to conda-forge for
conda-installed napari (including the bundle), so bundle users will not get this
plugin from their default source until a feedstock exists. This needs the PyPI
sdist to exist first, which is why it is a post-release step.

The entire runtime dependency closure is already on conda-forge: `nd2`,
`ome-types`, `resource_backed_dask_array` (underscores, not hyphens), `qtpy`,
`npe2`, `napari` and the rest, so only this package is missing.

```bash
conda install -c conda-forge grayskull conda-recipe-manager
grayskull pypi --use-v1-format napari-nd2-loader
```

staged-recipes wants the **v1 `recipe.yaml`** format now. `Meta.yaml` (v0) is
deprecated for new recipes. Put the result in `recipes/napari-nd2-loader/recipe.yaml`
in a fork of `conda-forge/staged-recipes` and open a PR there.

**Step 2. The announcements.** Drafts live in the maintainer's notes outside
this repository, not posted: an image.sc post, a napari Zulip message, and a
suggested issue on `tlambert03/nd2`. Read them before sending. The upstream one
in particular is a question, not a request.

**Step 3. GitHub repository topics.** Settings → topics:
`napari`, `napari-plugin`, `nd2`, `nikon`, `microscopy`, `bioimage`.

**Step 4. The badges that were left out.** The napari-hub badge and the
download-count badge are deliberately absent from the README, because both
render as broken or empty on release day.

The hub badge is a *week after* job, not a release-day one. The community hub
still serves the old shields endpoint and it still works -- checked on
2026-08-18, `https://api.napari-hub.org/shields/napari-animation` returns a
schemaVersion 1 payload in hub blue. For a plugin it has not indexed, including
this one today, it returns `"message": "unavailable"` in dark red. Indexing runs
about two hours behind PyPI, and this README *is* the PyPI description page from
the moment of upload, so adding the badge before the listing exists puts a
broken badge in front of the largest audience the page ever gets. Once
<https://napari-hub.org/plugins/napari-nd2-loader> resolves, add:

```markdown
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/napari-nd2-loader)](https://napari-hub.org/plugins/napari-nd2-loader)
```

The download-count badge waits on data rather than on indexing. A month is
enough for the number to mean something.

---

## If something goes wrong

**A bad upload cannot be replaced.** PyPI does not allow reuploading a version,
even after deleting it. Bump to `0.1.1` and release again.

**The tag was wrong.** If the workflow has not published yet, delete the tag
locally and remotely and re-tag. Once PyPI has accepted the upload, the version
is spent.

**Trusted publishing rejects the upload.** Almost always a mismatch between the
registered publisher and the workflow: the workflow filename, the environment
name, or the repository owner. The error names the field it did not match.

**The guard job failed.** It tells you which file disagrees. Run
`python scripts/bump_version.py <version>` rather than fixing them one at a
time, delete the tag, and start again from step 2.

**The plugin never appears on the hub.** Check, in this order: that
`Framework :: napari` is on the *published* PyPI metadata. That `visibility` in
`napari_nd2_loader/napari.yaml` is `public`. And that
`npe2 fetch napari-nd2-loader -m` returns the manifest. That last one is exactly what
the indexer reads, and it works on published packages only.
