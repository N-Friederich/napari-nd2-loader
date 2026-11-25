"""What must be true of a load group after every Update, checked against the viewer.

A helper any test can call after every press, naming which invariant broke and
for which pair rather than failing on a count. A leak that only appears after the
second or third press is invisible to any check that starts from a clean load.

It reads the registry's private per-viewer mapping on purpose. The questions it
asks are about bookkeeping that has no public accessor, and inventing one in the
package so that a test can ask would be a product change made for a test. The
one thing it must never do is answer a question by asking the same code the
product asks, so the "what is really there" side of every comparison is computed
by walking ``viewer.layers`` rather than by calling ``loaded_pairs``.
"""

from __future__ import annotations

from typing import Any

from napari_nd2_loader._files import DesiredState, plan_update
from napari_nd2_loader._registry import METADATA_KEY, registry

#: The six invariants, in the order they are checked. Named here so every
#: failure message uses the same words.
NAMES = (
    "pair-once",
    "registry-matches-viewer",
    "no-stale-reference",
    "one-recipe-per-layer",
    "one-layer-per-pair",
    "settled",
)


def _record(layer) -> dict | None:
    """The per-layer record, or None."""
    found = (getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
    return found if isinstance(found, dict) else None


def _pair(layer) -> tuple[int, int] | None:
    """The (position, channel) a layer says it came from, or None."""
    record = _record(layer)
    if record is None:
        return None
    try:
        return (int(record["position_index"]), int(record["channel_index"]))
    except (KeyError, TypeError, ValueError):
        return None


def _present(viewer) -> list:
    try:
        return list(viewer.layers)
    except (AttributeError, TypeError):
        return []


def _group(viewer, load_id: str | None):
    """The registry's own group object for this load, or None."""
    if load_id is None:
        return None
    return (registry._by_viewer.get(viewer) or {}).get(load_id)


def _name(layer) -> str:
    return str(getattr(layer, "name", "?"))


def group_layers(viewer, load_id: str | None) -> list:
    """Every layer in the viewer whose identity the registry files under ``load_id``.

    Walked from the viewer rather than from the group, so that a layer the
    registry has forgotten and a layer the registry remembers twice are both
    visible. ``load_id_of`` is identity only, which is the question that has a
    correct answer.
    """
    if load_id is None:
        return []
    return [layer for layer in _present(viewer) if registry.load_id_of(viewer, layer) == load_id]


def violations(viewer, entry, *, wanted: DesiredState | None = None, settled: bool = False) -> list[str]:
    """Every invariant this group breaks right now, each naming the pair.

    Args:
        viewer: The viewer the group lives in.
        entry: The file-list entry that owns the group.
        wanted: The desired state a fresh plan would be computed against. Needed
            only for the settled check, because "no difference" is a question
            about a selection and not about a group.
        settled: Whether the last press was a successful apply, in which case
            pressing Update again must do nothing.
    """
    broken: list[str] = []
    load_id = entry.load_id
    group = _group(viewer, load_id)
    here = _present(viewer)
    # BEFORE anything that prunes. The registry tidies a group at every look, and
    # `loaded_pairs` below is a look, so reading `group.refs` afterwards reports
    # the repaired state and the stale-reference invariant could never fire. The
    # referents are held for the duration so that no id can be reused under the
    # comparisons that follow.
    _held = [ref() for ref in (group.refs if group is not None else ())]
    refs_before = list(group.refs) if group is not None else []
    recipes_before = list(group.recipes) if group is not None else []
    released_before = list(group.released) if group is not None else []
    mine = group_layers(viewer, load_id)

    # 1. Every (position, channel) pair appears at most once in the group.
    seen: dict[tuple[int, int], list] = {}
    for layer in mine:
        pair = _pair(layer)
        if pair is None:
            broken.append(f"pair-once: layer '{_name(layer)}' is in group {load_id} and carries no record")
            continue
        seen.setdefault(pair, []).append(layer)
    for pair, layers in sorted(seen.items()):
        if len(layers) > 1:
            names = ", ".join(f"'{_name(layer)}'" for layer in layers)
            broken.append(f"pair-once: {pair} appears {len(layers)} times in group {load_id}, as {names}")

    # 2. What the registry believes is loaded is what is actually in the viewer.
    #    The "actual" side is built from the group's own references intersected
    #    with the viewer's list, without going through ``layers_of``, so a fault
    #    in that method's filtering or in the pruning it triggers shows up here.
    #    Beyond that the two sides do share their underlying data, because the
    #    references ARE what the registry believes, and this checks the reading
    #    of them rather than the data.
    believed = set(entry.loaded_pairs(viewer))
    actual = set()
    if group is not None:
        for ref in group.refs:
            layer = ref()
            pair = _pair(layer) if layer is not None else None
            if pair is not None and any(layer is candidate for candidate in here):
                actual.add(pair)
    for pair in sorted(actual - believed):
        broken.append(f"registry-matches-viewer: {pair} is in the viewer and the registry does not report it")
    for pair in sorted(believed - actual):
        broken.append(f"registry-matches-viewer: {pair} is reported loaded and no layer in the viewer carries it")

    # 3. Every reference the group holds points at a layer still in the viewer.
    if group is not None:
        for index, ref in enumerate(refs_before):
            layer = ref()
            if layer is None:
                broken.append(f"no-stale-reference: reference {index} of group {load_id} is dead")
                continue
            if not any(layer is candidate for candidate in here):
                pair = _pair(layer)
                broken.append(
                    f"no-stale-reference: reference {index} of group {load_id} points at "
                    f"'{_name(layer)}' {pair}, which is not in the viewer"
                )

    # 4. Every recipe belongs to a live layer, and every live layer has one.
    if group is not None:
        for index, recipe in enumerate(recipes_before):
            if recipe is None:
                continue
            ref = refs_before[index] if index < len(refs_before) else None
            layer = ref() if ref is not None else None
            if layer is None or not any(layer is candidate for candidate in here):
                broken.append(
                    f"one-recipe-per-layer: recipe {index} of group {load_id} describes "
                    f"({recipe.position}, {recipe.channel}) and its layer is not in the viewer"
                )
        for layer in mine:
            pair = _pair(layer)
            indices = [index for index, ref in enumerate(refs_before) if ref() is layer]
            if len(indices) != 1:
                broken.append(f"one-recipe-per-layer: {pair} is held by {len(indices)} references in group {load_id}")
                continue
            if registry.recipe_of(viewer, layer) is None:
                broken.append(f"one-recipe-per-layer: {pair} is in the viewer and nothing recorded how it was made")

    # 5. No pair is recorded under two different layer objects in the group's own
    #    bookkeeping. Wider than invariant 1, which only sees what is in the
    #    viewer: this reads every reference the group holds, so a pair whose
    #    layer was removed and loaded again is caught even while only one of the
    #    two is on screen.
    if group is not None:
        by_pair: dict[tuple[int, int], list] = {}
        for ref in refs_before:
            layer = ref()
            if layer is None:
                continue
            pair = _pair(layer)
            if pair is None:
                continue
            if not any(layer is candidate for candidate in by_pair.get(pair, ())):
                by_pair.setdefault(pair, []).append(layer)
        for pair, layers in sorted(by_pair.items()):
            if len(layers) > 1:
                names = ", ".join(f"'{_name(layer)}'" for layer in layers)
                broken.append(
                    f"one-layer-per-pair: group {load_id} records {pair} under {len(layers)} "
                    f"different layer objects, {names}"
                )

    # 5b. A layer parked because it left the viewer is not reported as loaded, and
    #     the parking holds one entry per layer at most. Parking exists so that a
    #     layer taken out and put straight back is not lost, and it must not
    #     become a second place stale state lives. A flat ceiling on the parking
    #     is not the property to check: a bulk removal larger than it is correct,
    #     and one entry for one layer standing twice is not.
    if group is not None:
        parked_ids: dict[int, str] = {}
        for ref, _data, _recipe in released_before:
            layer = ref()
            if layer is None:
                continue
            if id(layer) in parked_ids:
                broken.append(f"one-layer-per-pair: group {load_id} has parked '{_name(layer)}' {_pair(layer)} twice")
            parked_ids[id(layer)] = _name(layer)
        for ref, _data, _recipe in released_before:
            layer = ref()
            if layer is not None and any(layer is candidate for candidate in here):
                broken.append(
                    f"registry-matches-viewer: group {load_id} has '{_name(layer)}' {_pair(layer)} "
                    "parked while it is in the viewer"
                )

    # 6. Pressing Update again would do nothing.
    if settled:
        if wanted is None:
            raise TypeError("the settled check needs the desired state a fresh plan would be computed against")
        plan = plan_update(entry, viewer, lazy_wanted=wanted.strategy == "lazy", wanted=wanted)
        if plan.blocked:
            broken.append(f"settled: a fresh plan is blocked: {plan.blocked}")
        elif plan:
            broken.append(
                f"settled: a fresh plan still wants to do something: add={list(plan.add)} "
                f"replace={list(plan.replace)} transform={list(plan.transform)} remove={list(plan.remove)}"
            )
    return broken


def check(viewer, entry, *, where: str = "", wanted: DesiredState | None = None, settled: bool = False) -> None:
    """Raise naming every invariant this group breaks, or return quietly."""
    broken = violations(viewer, entry, wanted=wanted, settled=settled)
    if broken:
        head = f"after {where}: " if where else ""
        raise AssertionError(head + f"{len(broken)} invariant(s) broken\n  " + "\n  ".join(broken))


def orphans(viewer) -> list:
    """Layers this plugin loaded that no row of the file list can reach.

    The list exists so that every load has something pointing at it. A layer that
    is ours, is in the viewer, and belongs to no entry is one the panel can
    neither update nor remove.
    """
    from napari_nd2_loader._files import for_viewer

    reachable: list = []
    for entry in for_viewer(viewer).entries():
        reachable.extend(entry.layers(viewer))
    return [
        layer
        for layer in _present(viewer)
        if registry.owns(viewer, layer) and not any(layer is candidate for candidate in reachable)
    ]


def check_all(viewer, *, where: str = "") -> None:
    """Every entry's invariants, and that no layer of ours is unreachable."""
    from napari_nd2_loader._files import for_viewer

    broken: list[str] = []
    for entry in for_viewer(viewer).entries():
        broken.extend(f"row '{entry.name}': {line}" for line in violations(viewer, entry))
    stranded = orphans(viewer)
    if stranded:
        names = ", ".join(f"'{_name(layer)}'" for layer in stranded)
        broken.append(f"reachable: {len(stranded)} layer(s) of ours belong to no row, {names}")
    if broken:
        head = f"after {where}: " if where else ""
        raise AssertionError(head + f"{len(broken)} invariant(s) broken\n  " + "\n  ".join(broken))


def describe(viewer, entry, *, wanted: DesiredState | None = None) -> str:
    """The whole state, for printing between presses while a failure is chased down."""
    load_id = entry.load_id
    lines = [
        f"path            {entry.path}",
        f"entry.load_id   {load_id}",
        f"selection       positions={list(entry.selection.positions)} channels={list(entry.selection.channels)} "
        f"memory={entry.selection.memory} units={entry.selection.units} resample={entry.selection.resample}",
        f"viewer.layers   {len(_present(viewer))}",
    ]
    for index, layer in enumerate(_present(viewer)):
        owner = registry.load_id_of(viewer, layer)
        recipe = registry.recipe_of(viewer, layer) if owner else None
        lines.append(
            f"  [{index}] '{_name(layer)}' pair={_pair(layer)} group={str(owner)[:8] if owner else None} "
            f"recipe={'yes' if recipe is not None else 'no'}"
        )
    groups: dict[str, Any] = registry._by_viewer.get(viewer) or {}
    lines.append(f"registry groups {len(groups)}")
    for gid, candidate in groups.items():
        alive = sum(1 for ref in candidate.refs if ref() is not None)
        shown = sum(1 for ref in candidate.refs if any(ref() is layer for layer in _present(viewer)))
        recipes = sum(1 for recipe in candidate.recipes if recipe is not None)
        lines.append(
            f"  {gid[:8]} refs={len(candidate.refs)} alive={alive} in-viewer={shown} recipes={recipes}"
            + ("  <- entry" if gid == load_id else "")
        )
    lines.append(f"loaded_pairs    {sorted(entry.loaded_pairs(viewer))}")
    if wanted is not None:
        plan = plan_update(entry, viewer, lazy_wanted=wanted.strategy == "lazy", wanted=wanted)
        lines.append(
            f"plan            add={list(plan.add)} keep={list(plan.keep)} replace={list(plan.replace)} "
            f"transform={list(plan.transform)} remove={list(plan.remove)} conflict={list(plan.conflict)}"
        )
    broken = violations(viewer, entry, wanted=wanted, settled=False)
    lines.append(f"violations      {len(broken)}")
    lines.extend(f"  {line}" for line in broken)
    return "\n".join(lines)
