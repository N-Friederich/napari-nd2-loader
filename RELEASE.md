# Releasing napari-nd2

Everything here has been built and tested. Nothing has been fired.

The shape of a release: you run one script, commit, and push a tag. The workflow
does the rest, and stops at the first thing that disagrees.

---

## The repository this history starts in

This repository is one commit deep on purpose. The development history was
collapsed before it was published, and the tree is the whole of it.

A repository created fresh under the same name inherits **nothing** from any
earlier one. Everything in the next section is keyed to the repository, not to
the account, so every step of it is done again:

- **Delete or rename the earlier repository first.** GitHub will not create a
  second one of the same name under the same account, and the PyPI publisher
  below names owner and repository, so the name has to be the one this plugin
  is published from.
- **The two environments**, `pypi` and `testpypi`, are per-repository. A new
  repository has none, and the upload is rejected without them.
- **The PyPI and TestPyPI trusted publishers** name the owner and the
  repository. If either was registered against the earlier repository, edit it
  or register it again. The workflow filename and the environment names do not
  change.
- **Codecov** installs per repository. Install the app on the new one and add
  `CODECOV_TOKEN` again. Until then the badge reads "unknown" and CI stays
  green, which is the designed behaviour, not a failure.
- **The Zenodo switch** is per repository. The earlier repository's switch,
  if it was ever on, has no effect here. Turn it on for the new repository, and
  only immediately before the tag.

### The order for the new repository

1. Push `main` to the empty repository (commands below). Nothing else.
2. **Wait for the first CI run and see it green on all ten jobs** before
   anything is tagged. It is the first run this repository has ever done, so
   nothing about it is known: the workflow files are new to it, the caches are
   empty and the Codecov secret is not there yet.
3. **The review round happens now, while the repository is still private.**
   That is what it is for.
4. Make it public, then the rest of "The order, for the first release" below.
   The tag is last, and it comes after the review round, never during it.

### Pushing to the new empty remote

```bash
git remote add origin https://github.com/N-Friederich/napari-nd2.git
git push -u origin main
```

That is the whole of it. No tag, no force, no other branch.

---

## One-time setup, and only you can do these

### 1. Make the repository public

It is private today. Four things depend on this and none can be worked around:

- **Zenodo cannot archive a private repository.** "Zenodo can only access public
  repositories, so make sure the repository you want to archive is public."
- napari-hub links to the source repository.
- PyPI Trusted Publishing verifies the workflow against a repository it can see.
- The CI badge and the demo GIF in the README return 404 for anonymous readers
  while the repo is private, and that README becomes the PyPI description page
  the moment you upload. A broken image there is worse than no image.

### 2. Register the trusted publisher on PyPI

Prerequisites, both of which are enforced by the form itself: **two-factor
authentication enabled**, and a **verified primary email**. Without them the
"Add" button is rendered disabled with no explanation.

`napari-nd2` does not exist on PyPI yet, so this is the *pending publisher*
path: the account sidebar, not a project page, because there is no project.

Go to <https://pypi.org/manage/account/publishing/> and fill in the GitHub
Actions form:

| Field | Value |
|---|---|
| PyPI Project Name | `napari-nd2` |
| Owner | `N-Friederich` |
| Repository name | `napari-nd2` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

Two things that catch people:

- **Workflow name is a bare filename.** `release.yml`, not
  `.github/workflows/release.yml`. PyPI rejects anything containing a path.
- **A pending publisher does not reserve the name.** PyPI says so on the form:
  it "does not create a project or reserve a project's name until it is actually
  used to publish", and if someone else registers `napari-nd2` first, your
  pending publisher is invalidated. The name was free on 2026-08-17 (the JSON
  API returns 404 on both indexes. The HTML project page is behind a bot
  challenge and answers 200 for *every* name, so do not check it that way).

On the first successful publish it converts to a normal publisher and moves to
<https://pypi.org/manage/project/napari-nd2/settings/publishing/>. Nothing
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

Optional. `CITATION.cff` carries commented-out `orcid:` lines under each author.
Uncomment and fill in the real identifiers, or leave them out. Do not put zeros
there: a zeroed ORCID passes every validator and travels into the Zenodo record
looking real.

### 6. Codecov, for the coverage badge

The README carries a Codecov badge and `ci.yml` uploads to it, but the upload is
deliberately non-fatal (`fail_ci_if_error: false`), so until this is done CI stays
green and the badge reads "unknown". Nothing breaks. The badge is just empty.

1. Do this after step 1, once the repository is public. Codecov handles private
   repositories too, but the badge is served publicly and there is no reason to
   have it before there is anyone to show it to.
2. <https://app.codecov.io> → **Log in with GitHub** and authorize.
3. Install the Codecov GitHub App when prompted, at <https://github.com/apps/codecov>
   → account `N-Friederich` → **Only select repositories** → `napari-nd2` →
   **Install**.
4. In Codecov, open `napari-nd2` (it lists as not yet configured) → **Configure**,
   and copy the **repository upload token**. It is also under the repository's
   **Settings → General** in Codecov.
5. On GitHub: **Settings → Secrets and variables → Actions → New repository
   secret**. The name must be exactly `CODECOV_TOKEN`, because `ci.yml` reads
   `secrets.CODECOV_TOKEN`, and a near miss fails silently, because a missing
   secret is an empty string and the step is set not to fail the run.
6. Re-run CI, or push. One matrix cell uploads: Ubuntu, Python 3.12, current
   napari, PyQt6. The step prints a result URL, and the badge turns from
   "unknown" into a percentage after the first upload lands on `main`.

### 7. Zenodo, but not yet

**Do this immediately before the first real release, not now.** Zenodo archives
every published GitHub release, *including pre-releases*, and a Zenodo record can
never be deleted. See "Zenodo" below for the full sequence.

---

## The order, for the first release

Each step needs the one before it.

1. **Make the repository public.** Until then `raw.githubusercontent.com`
   answers 404 for the README's images, Zenodo cannot see the repository, and
   Trusted Publishing has nothing to verify a workflow against.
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
5. **Push the tag.** The workflow re-pins the README's URLs from the media
   commit to the tag before it builds, checks that every one of those tag URLs
   answers 200 and refuses to publish if one does not, uploads to PyPI, and only
   then creates the GitHub release that Zenodo archives.

What the re-pin does, and nothing else: `python scripts/pin_readme_assets.py
--ref v0.1.0` turns every relative path in the README, six today, the GIF, the
two screenshots, `docs/SAMPLE_DATA.md`, `CITATION.cff` and `LICENSE`, into an
absolute `raw.githubusercontent.com` URL at that ref, and re-points any such
URL already in the file. A reader of the PyPI page then gets the Markdown and
text files raw. Run twice, it gives the same file as run once, and
`tests/test_pin_readme_assets.py` pins that. The sdist and the wheel built in
that window carry the tag URLs in their `long_description`, and
`scripts/check_long_description.py` refuses the build if any relative path is
left in either, which `twine check` would not notice; the working tree is put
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
git tag -a v0.1.0 -m "napari-nd2 0.1.0"
git push origin main v0.1.0
```

That is the whole release. The tag starts the workflow, which runs in this
order and stops at the first failure:

1. **guard**: the tag, `pyproject.toml` and `CITATION.cff` must all say the same
   version. `Date-released` must be within a day of the tagged commit's date;
   `CHANGELOG.md` must have a `## [0.1.0]` section. `CITATION.cff` must validate
   as CFF 1.2.0. Every failure names the file to fix.
2. **build**: sdist and wheel, `twine check --strict`, `check-manifest`, install
   the wheel into a clean venv, confirm `napari.yaml` and the `napari.manifest`
   entry point are in *both* distributions, import both entry paths, `npe2
   validate`, and `npe2 list` showing the plugin.
3. **pypi**: Trusted Publishing upload. No token anywhere.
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
/tmp/verify/bin/pip install napari-nd2
/tmp/verify/bin/python -c "import napari_nd2; print('ok')"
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
  napari-nd2
/tmp/rehearse/bin/python -c "import napari_nd2; print(napari_nd2.get_reader('/x.nd2'))"
```

The extra index is needed because TestPyPI does not mirror napari or nd2.

Note that TestPyPI burns version numbers the same way PyPI does. Rehearse with a
version you do not intend to release, or accept that `0.1.0` is spent there.

---

## What happens after, and when

**PyPI** is immediate. The page is live as soon as the upload finishes.
PEP 740 attestations are on by default in `gh-action-pypi-publish` and require
Trusted Publishing, which this uses, so provenance appears automatically at
`https://pypi.org/integrity/napari-nd2/<version>/<filename>/provenance`.

**The in-app plugin manager: about two hours.** napari's plugin manager reads
`api.napari.org/api`, which is npe2api. npe2api re-indexes PyPI on a cron of
`0 */2 * * *`, every two hours, by browsing for the `Framework :: napari`
classifier.

**napari-hub.org: up to about eight hours.** The hub is now the community
`napari/hub-lite` static site, built from npe2api data, and it rebuilds four
times a day (02:20, 08:20, 14:20 and 20:20 UTC). So: two hours to be indexed,
then up to six more for the next site build. Nothing is wrong if the plugin is
not there an hour after release, and there is nothing to submit. The listing is
generated from PyPI metadata, `README.md` and `napari_nd2/napari.yaml`.

**Check on the day it appears:** open <https://napari-hub.org/plugins/napari-nd2>
and confirm the demo GIF renders.

The README points at its images with absolute `raw.githubusercontent.com` URLs
pinned to the commit that made them, because napari-hub renders the README with
no repository behind it. `scripts/pin_readme_assets.py` re-points every one of
them at the release tag immediately before the build, so a release's description
page keeps showing the images that release shipped with rather than whatever
`main` points at later, and the release workflow refuses to publish if any of
those tag URLs does not answer 200. Never point them at a branch to "fix" them.
After regenerating the media, commit the files first and then pin the README to
that commit in a second commit; the SHA is not known before the first.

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
   `N-Friederich/napari-nd2` on. Confirm the webhook appeared under the repo's
   **Settings → Webhooks**.
2. Actions → **Release** → *Run workflow* on `main`, with **`zenodo_rehearsal`
   ticked**.
   That publishes to TestPyPI and then creates a throwaway release tagged
   `rehearsal-<run_id>`. The tag deliberately does not start with `v`, so it can
   never trigger the real release path. It is a normal release, not a
   pre-release, because Zenodo would archive a pre-release too and marking it
   would only make the rehearsal less like the real thing.
3. Wait a few minutes, then check the sandbox record: title `napari-nd2`, all
   four authors, and the abstract from `CITATION.cff`.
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
2. Toggle `N-Friederich/napari-nd2` on at
   <https://zenodo.org/account/settings/github/>.
3. Push the tag. The workflow publishes to PyPI, creates the GitHub release, and
   Zenodo archives it within minutes.

---

## Badges, and what renders when

Moved here from a long HTML comment at the top of README.md, because a public
README should not carry its own release notes.

The eight badges in the README fall into three groups:

- **Renders today:** Ruff and pre-commit. Both are static shields.
- **Renders from the moment the repository is public:** CI and License. Both read
  the GitHub API and 404 while the repository is private.
- **Renders from the moment 0.1.0 is on PyPI:** the PyPI version badge and the
  Python-versions badge. Until the upload they read "package or version not
  found". Codecov reads "unknown" until the first report lands, which is the CI
  run on the first public push.

None of them renders as an *error* in between, so all eight can be committed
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
grayskull pypi --use-v1-format napari-nd2
```

staged-recipes wants the **v1 `recipe.yaml`** format now. `Meta.yaml` (v0) is
deprecated for new recipes. Put the result in `recipes/napari-nd2/recipe.yaml`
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
<https://napari-hub.org/plugins/napari-nd2> resolves, add:

```markdown
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/napari-nd2)](https://napari-hub.org/plugins/napari-nd2)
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
`napari_nd2/napari.yaml` is `public`. And that
`npe2 fetch napari-nd2 -m` returns the manifest. That last one is exactly what
the indexer reads, and it works on published packages only.
