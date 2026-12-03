# SPDX-License-Identifier: MIT
"""singlet.atlas is the public name of the atlas cell index client (singlet.s1.atlas), next to three retired functions."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import textwrap

import pytest


@pytest.fixture(scope="module")
def modules():
    return importlib.import_module("singlet.atlas"), importlib.import_module("singlet.s1.atlas")


@pytest.mark.parametrize(
    "name", ["find_cells", "count_cells", "gather", "Index", "IndexError_", "OverBudget"]
)
def test_the_client_is_the_same_object_under_both_names(modules, name):
    public, client = modules
    assert getattr(public, name) is getattr(client, name)
    assert name in public.__all__


def test_from_import_works_as_the_site_prints_it():
    from singlet import atlas

    assert callable(atlas.gather)
    assert atlas.gather.__module__ == "singlet.s1.atlas"


@pytest.mark.parametrize(
    "name", ["plan_gather", "estimate_cost", "read_gather_stream", "Query", "Shard"]
)
def test_other_public_names_are_reachable(modules, name):
    public, client = modules
    assert getattr(public, name) is getattr(client, name)
    assert name in dir(public)


def test_private_and_unknown_names_are_not_forwarded(modules):
    public, client = modules
    assert hasattr(client, "_query_json")
    with pytest.raises(AttributeError):
        public._query_json  # noqa: B018
    with pytest.raises(AttributeError, match="no attribute 'no_such_thing'"):
        public.no_such_thing  # noqa: B018


def test_retired_functions_keep_their_names_and_still_raise(modules):
    public, client = modules
    # the retired placeholders are functions of this module, not of the client
    for name in ("index", "sample", "search"):
        assert not hasattr(client, name)
        assert getattr(public, name).__module__ == "singlet.atlas.client"
    with pytest.raises(NotImplementedError, match="not in service"):
        public.search(tissue="lung")
    # the client's Index class and the retired index() function are different names
    assert public.Index is client.Index
    assert public.index is not public.Index


def test_plain_import_singlet_reaches_it_without_loading_it_up_front():
    """`import singlet; singlet.atlas.gather` works in a fresh interpreter, and `import singlet` alone does not load it."""
    code = textwrap.dedent(
        """
        import sys, singlet
        assert 'singlet.atlas' not in sys.modules
        assert singlet.atlas.gather.__name__ == 'gather'
        assert 'singlet.atlas' in sys.modules
        try:
            singlet.no_such_name
        except AttributeError as e:
            assert 'no_such_name' in str(e)
        else:
            raise SystemExit('a missing name must raise AttributeError')
        """
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
