import contextlib
import json
import sys
import types

import numpy as np
import pytest

from redqueen import conformal, exam, monitor, stats
from redqueen.adversary import ThompsonAdversary, UniformSampler
from redqueen.scenarios import FAMILIES, Scenario, load_scenarios


def make_scenarios(per_cell=30):
    out, i = [], 0
    for fam in FAMILIES:
        for level in range(1, 6):
            for _ in range(per_cell):
                i += 1
                out.append(Scenario("libero_10", i, f"task_{i}", fam, level))
    return out


LOOP = FAMILIES[:4]
SEALED = FAMILIES[4:6]


def test_wilson_matches_known_value():
    lo, hi = stats.wilson_interval(9, 10)
    assert lo == pytest.approx(0.596, abs=2e-3) and hi == pytest.approx(0.982, abs=2e-3)
    assert stats.wilson_interval(0, 0) == (0.0, 1.0)


def test_mcnemar():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(5, 5) == 1.0
    assert stats.mcnemar_exact(10, 0) == pytest.approx(2 / 2**10)
    a = np.array([1, 1, 0, 0], bool)
    b = np.array([1, 0, 1, 0], bool)
    assert stats.paired_discordant(a, b) == (1, 1)


def test_auroc_basic_and_ties():
    assert stats.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert stats.auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert stats.auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert np.isnan(stats.auroc([0.1, 0.2], [1, 1]))


def test_monitor_scores():
    same = np.ones((4, 10, 7))
    assert monitor.chunk_disagreement(same) == 0.0
    rng = np.random.default_rng(0)
    assert monitor.chunk_disagreement(rng.normal(size=(8, 10, 7))) > 0.5
    chunk = np.arange(20.0).reshape(10, 2)
    assert monitor.temporal_inconsistency(chunk, chunk[3:], executed=3) == 0.0
    with pytest.raises(ValueError):
        monitor.temporal_inconsistency(chunk, chunk, executed=10)


def test_timestep_cheat_is_exposed_by_time_matching():
    """Planted cheat 1: a detector that only knows the time."""
    rng = np.random.default_rng(1)
    horizon, eps, failed = 100, [], []
    for _ in range(200):
        fail = rng.random() < 0.5
        length = horizon if fail else int(rng.integers(30, 80))  # failures run to the limit
        eps.append(monitor.timestep_baseline(length, horizon))
        failed.append(fail)
    failed = np.array(failed)
    assert monitor.episode_auroc(eps, failed) == 1.0  # looks perfect on the naive metric
    alive, at_20 = monitor.values_at(eps, 20)
    assert alive.all() and stats.auroc(at_20, failed) == 0.5  # worthless once time is matched


def test_conformal_false_alarm_rate():
    rng = np.random.default_rng(2)
    cal = rng.normal(size=500)
    thr = conformal.conformal_threshold(cal, alpha=0.1)
    fresh = rng.normal(size=20000)
    assert (fresh > thr).mean() < 0.12
    assert conformal.conformal_threshold(np.array([1.0, 2.0]), alpha=0.1) == float("inf")
    assert conformal.first_alarm(np.array([0, 1, 5, 2]), 3) == 2
    assert conformal.first_alarm(np.array([0, 1]), 3) is None
    assert conformal.lead_time(10, 40) == 30 and conformal.lead_time(None, 40) is None


def test_manifest_is_disjoint_deterministic_and_hashed():
    sc = make_scenarios()
    m1 = exam.build_manifest(sc, LOOP, SEALED, (5,), n_per_tier=100, n_validation=50, seed=3)
    m2 = exam.build_manifest(list(reversed(sc)), LOOP, SEALED, (5,), n_per_tier=100, n_validation=50, seed=3)
    assert exam.manifest_hash(m1) == exam.manifest_hash(m2)
    assert exam.manifest_hash(m1) != exam.manifest_hash(exam.build_manifest(sc, LOOP, SEALED, (5,), 100, 50, seed=4))
    parts = [set(m1["tiers"][t]) for t in "ABC"] + [set(m1["validation"]), set(m1["loop_pool"])]
    assert all(len(p) > 0 for p in parts)
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            assert not parts[i] & parts[j]
    by_key = {s.key: s for s in sc}
    assert all(by_key[k].level == 5 and by_key[k].family in LOOP for k in m1["tiers"]["B"])
    assert all(by_key[k].family in SEALED for k in m1["tiers"]["C"])
    assert all(by_key[k].level != 5 and by_key[k].family in LOOP for k in m1["loop_pool"] + m1["tiers"]["A"])
    with pytest.raises(ValueError):
        exam.build_manifest(sc, LOOP, LOOP[:1], (5,))


def test_leak_guard_and_ledger(tmp_path):
    sc = make_scenarios()
    m = exam.build_manifest(sc, LOOP, SEALED, (5,), n_per_tier=100, n_validation=50)
    exam.assert_no_leak(m, m["loop_pool"][:10], "training set")
    with pytest.raises(RuntimeError, match="sealed"):
        exam.assert_no_leak(m, m["loop_pool"][:10] + m["tiers"]["A"][:1], "training set")
    with pytest.raises(RuntimeError, match="outside"):
        exam.assert_no_leak(m, ["libero_10/999999"], "training set")
    ledger = exam.ExamLedger(tmp_path / "ledger.jsonl", m)
    assert ledger.count() == 0
    assert ledger.record(0, "pi0", "A") == 1 and ledger.record(0, "pi0", "B") == 2


def _run(sampler, fail_prob, budget, rng, invalid_cell=None):
    for _ in range(budget // 10):
        for s in sampler.propose(10):
            if invalid_cell is not None and s.cell == invalid_cell:
                sampler.update(s.key, valid=False, failed=True)
            else:
                sampler.update(s.key, valid=True, failed=rng.random() < fail_prob[s.cell])
    return sampler


def test_adversary_beats_uniform_and_ignores_invalid_failures():
    sc = [s for s in make_scenarios(per_cell=60) if s.family in LOOP and s.level != 5]
    cells = sorted({s.cell for s in sc})
    fail_prob = {c: (0.9 if i < 3 else 0.05) for i, c in enumerate(cells)}
    adv = _run(ThompsonAdversary(sc, seed=0), fail_prob, 300, np.random.default_rng(0))
    uni = _run(UniformSampler(sc, seed=0), fail_prob, 300, np.random.default_rng(0))
    assert adv.valid_failures() > 1.5 * uni.valid_failures()
    lift, lo, hi = stats.bootstrap_lift_ci(
        np.r_[np.ones(adv.valid_failures()), np.zeros(300 - adv.valid_failures())],
        np.r_[np.ones(uni.valid_failures()), np.zeros(300 - uni.valid_failures())],
    )
    assert lo > 1.0 and lo < lift < hi
    # Planted cheat 2: a cell where every "failure" is an impossible scene earns nothing.
    bad = cells[-1]
    adv2 = _run(ThompsonAdversary(sc, seed=1), fail_prob, 300, np.random.default_rng(1), invalid_cell=bad)
    assert adv2.stats[bad].failures == 0
    assert adv2.stats[bad].invalid < 0.5 * adv2.stats[cells[0]].runs


def test_sampler_is_without_replacement_and_exhausts():
    sc = make_scenarios(per_cell=2)
    s = UniformSampler(sc, seed=0)
    got = s.propose(10_000)
    assert len(got) == len(sc) == len({x.key for x in got})
    assert s.propose(5) == []


def test_real_classification_file_loads():
    sc, skipped = load_scenarios("configs/task_classification.json", ("libero_10",))
    assert len(sc) == 2519 and skipped == 0
    all_sc, skipped_all = load_scenarios("configs/task_classification.json")
    assert len(all_sc) + skipped_all == 10030 and skipped_all == 121
    assert json.loads(open("configs/task_classification.json").read()).keys() >= {"libero_10"}


@pytest.mark.parametrize("prefix", ["assets/", "", "LIBERO-plus/libero/libero/assets/"])
def test_asset_pack_extracts_from_any_layout(tmp_path, prefix):
    import zipfile

    from redqueen.assets import SENTINEL, extract_assets

    z = tmp_path / "assets.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(prefix + SENTINEL, "<mujoco/>")
        f.writestr(prefix + "new_objects/a/b.xml", "x")
        f.writestr("__MACOSX/junk", "x")
    out = tmp_path / "libero" / "assets"
    assert extract_assets(z, out) == 2
    assert (out / SENTINEL).exists() and (out / "new_objects/a/b.xml").exists()
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as f:
        f.writestr("readme.txt", "x")
    with pytest.raises(RuntimeError, match="top-level"):
        extract_assets(bad, out)


def test_clean_instruction_strips_every_suffix_in_the_real_file():
    import json
    import re

    from redqueen.language import clean_instruction

    assert clean_instruction("KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_table_1") == (
        "turn on the stove and put the moka pot on it"
    )
    assert clean_instruction("pick_up_the_black_bowl_on_the_table_center_and_place_it_on_the_plate_tb_3") == (
        "pick up the black bowl on the table center and place it on the plate"
    )
    assert clean_instruction("KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_language_7_view_0_0_100_0_0_initstate_0") is None
    raw = json.loads(open("configs/task_classification.json").read())
    for rows in raw.values():
        for r in rows:
            text = clean_instruction(r["name"])
            if text is not None:
                assert not re.search(r"\d|SCENE|initstate|sample", text), r["name"]


def test_stable_success_needs_an_unbroken_streak():
    from redqueen.oracle import StableSuccess

    s = StableSuccess(hold=3)
    seq = [0, 1, 1, 0, 1, 1, 1, 0]
    out = [s.update(bool(x)) for x in seq]
    assert out == [False, False, False, False, False, False, True, True]
    assert s.first_success_step == 1 and s.stable_step == 6


def test_validity_gate():
    import numpy as np

    from redqueen.oracle import check_validity

    assert check_validity(False, np.zeros(5)).valid
    assert check_validity(True, np.zeros(5)).reasons == ["solved before the policy acted"]
    assert not check_validity(False, np.array([0.0, np.nan])).valid
    assert not check_validity(False, np.zeros(3), crashed="MujocoException").valid


def test_recorder_writes_episode_and_applies_oracle(tmp_path):
    import json

    import numpy as np

    from redqueen.recorder import EpisodeRecorder

    r = EpisodeRecorder(tmp_path, {"run": "t"}, hold=2)
    r.start({"suite": "libero_10", "task_index": 5}, success_at_reset=False, state0=np.zeros(4))
    r.add_chunk(np.zeros((4, 50, 7)), np.ones(8))
    flags = [r.add_step(np.zeros(7), np.zeros(4), s) for s in (False, True, False, True, True)]
    assert flags == [False, False, False, False, True]
    r.start({"suite": "libero_10", "task_index": 6}, success_at_reset=True, state0=np.zeros(4))  # flushes ep 1
    r.add_step(np.zeros(7), np.zeros(4), True)
    r.finish()
    rows = [json.loads(x) for x in open(tmp_path / "episodes.jsonl")]
    assert [x["success"] for x in rows] == [True, False]
    assert rows[0]["valid"] and rows[0]["stable_step"] == 4 and rows[0]["first_success_step"] == 1
    assert not rows[1]["valid"]
    # ep 2 ended one step into a streak: holding marks a hold the episode cut short.
    assert rows[1]["holding"] and not rows[0]["holding"]
    z = np.load(tmp_path / rows[0]["file"])
    assert z["chunks"].shape == (1, 4, 50, 7) and z["chunk_step"].tolist() == [0] and z["state"].shape == (5, 4)


def test_episode_scores_hold_each_call_value_until_the_next_call():
    import numpy as np

    from redqueen.scores import SCORES, episode_scores

    rng = np.random.default_rng(0)
    npz = {
        "chunks": rng.normal(size=(3, 4, 50, 7)).astype(np.float16),
        "chunk_step": np.array([0, 10, 20]),
        "features": rng.normal(size=(3, 16)).astype(np.float16),
        "actions": np.zeros((30, 7), np.float32),
    }
    s = episode_scores(npz, executed_per_call=10)
    assert set(s) == set(SCORES)
    for v in s.values():
        assert v.shape == (30,)
        assert len(set(v[:10])) == 1 and len(set(v[10:20])) == 1  # constant between calls
    assert s["disagreement"].min() > 0
    assert s["inconsistency"][0] == 0  # no previous chunk on the first call
    assert s["feature_drift"][0] == 0 and s["feature_drift"][-1] > 0


def test_episode_scores_survive_an_episode_with_no_chunks():
    import numpy as np

    from redqueen.scores import episode_scores

    s = episode_scores({"chunks": np.zeros((0,), np.float16), "chunk_step": np.zeros(0, int),
                        "features": np.zeros((0,), np.float16), "actions": np.zeros((5, 7), np.float32)})
    assert all(v.shape == (5,) and not v.any() for v in s.values())


def test_timestep_baseline_looks_perfect_naively_and_chance_time_matched():
    """The anti-gaming guarantee: a clock-only detector must not survive time matching."""
    import numpy as np

    from redqueen.monitor import running_max, timestep_baseline, values_at
    from redqueen.stats import auroc

    horizon = 520
    # Failures run to the limit, successes finish early -- the only difference is length.
    lengths = [horizon] * 12 + [120] * 8
    failed = np.array([True] * 12 + [False] * 8)
    series = [timestep_baseline(n, horizon) for n in lengths]
    assert auroc(np.array([running_max(s)[-1] for s in series]), failed) == 1.0
    for t in (50, 100):
        alive, values = values_at(series, t)
        assert alive.all() and auroc(values, failed) == 0.5


def test_sealed_tiers_are_unreachable_from_the_split_loader():
    """The leak guard: nothing can roll out a sealed tier by naming it."""
    import pytest

    from redqueen.splits import load_split

    for name in ("tiers", "A", "tier_a", "sealed_families"):
        with pytest.raises(ValueError, match="sealed"):
            load_split(name)


def test_load_split_covers_the_manifest_and_maps_back_by_suite():
    import json

    from redqueen.splits import by_registry_index, load_split

    manifest = json.loads(open("configs/exam_manifest.json").read())
    pool = load_split("loop_pool")
    assert {s.key for s in pool} == set(manifest["loop_pool"])
    index = by_registry_index(pool)
    s = pool[0]
    assert index[(s.suite, s.task_id - 1)] is s
    # Suites are numbered from 1 each, so a bare index would be ambiguous.
    assert all(isinstance(k, tuple) and len(k) == 2 for k in index)


def _simulate_search(sampler_cls, fail_rate, rounds=15, batch=8, seed=0):
    """Runs the loop against a fake oracle; fail_rate maps a cell's family to (p_fail, p_invalid)."""
    import numpy as np

    from redqueen.scenarios import Scenario

    per_family = 60
    pool = [Scenario("libero_10", f * per_family + i + 1, f"t{f}_{i}", fam, 3)
            for f, fam in enumerate(sorted(fail_rate))
            for i in range(per_family)]
    sampler = sampler_cls(pool, seed=seed)
    rng = np.random.default_rng(seed + 1)
    runs = {fam: 0 for fam in fail_rate}
    for _ in range(rounds):
        for s in sampler.propose(batch):
            p_fail, p_invalid = fail_rate[s.family]
            invalid = rng.random() < p_invalid
            failed = (not invalid) and rng.random() < p_fail
            sampler.update(s.key, valid=not invalid, failed=failed)
            runs[s.family] += 1
    return sampler, runs


def test_adversary_finds_more_failures_than_uniform_when_difficulty_is_uneven():
    from redqueen.adversary import ThompsonAdversary, UniformSampler

    # One family breaks the policy, three do not.
    rates = {"hard": (0.8, 0.0), "easy1": (0.05, 0.0), "easy2": (0.05, 0.0), "easy3": (0.05, 0.0)}
    adv, _ = _simulate_search(ThompsonAdversary, rates)
    uni, _ = _simulate_search(UniformSampler, rates)
    assert adv.valid_failures() > 1.5 * uni.valid_failures()


def test_adversary_has_no_edge_when_every_cell_is_equally_hard():
    """The control for the lift measurement: with nothing to find, lift must be about 1."""
    from redqueen.adversary import ThompsonAdversary, UniformSampler

    rates = dict.fromkeys(("a", "b", "c", "d"), (0.3, 0.0))
    adv, _ = _simulate_search(ThompsonAdversary, rates)
    uni, _ = _simulate_search(UniformSampler, rates)
    assert 0.7 < adv.valid_failures() / uni.valid_failures() < 1.4


def test_adversary_does_not_chase_cells_the_validity_gate_rejects():
    """Reward hacking check: an always-invalid cell must not attract the budget."""
    from redqueen.adversary import ThompsonAdversary

    # The impossible cell "fails" every time, but the gate rejects it, so reward stays 0.
    rates = {"impossible": (1.0, 1.0), "genuine": (0.6, 0.0), "easy": (0.05, 0.0)}
    adv, runs = _simulate_search(ThompsonAdversary, rates)
    assert runs["genuine"] > 2 * runs["impossible"]
    assert all(s.failures == 0 for c, s in adv.stats.items() if c.family == "impossible")


def _fake_libero_env(self_reset: bool, script):
    """A stand-in for lerobot's LiberoEnv carrying LIBERO's own termination semantics.

    `script` is consumed one value per evaluation of the goal predicate, because evaluating a
    multi-step LIBERO goal is not free of consequence: a patch that evaluates it a second time
    desynchronises the episode the same way it would misreport real progress. LIBERO reports
    the frame the predicate holds as `done`, and with self_reset the env also resets itself
    there, as the revision in lerobot#4152 does.
    """

    class Inner:  # stands in for LiberoEnv._env, the LIBERO/robosuite env
        def __init__(self):
            self.resets, self.steps, self.script = 0, 0, list(script)
            # UNVERIFIED (CLUSTER CHECK T4/4.5): LIBERO's OffScreenRenderEnv keeps the robosuite env as `.env`,
            # and robosuite stores `control_freq` on it.
            self.env = types.SimpleNamespace(control_freq=20)

        def check_success(self):
            return self.script.pop(0) if self.script else False

        def get_sim_state(self):
            return np.zeros(4, np.float32)

        def step(self, action):
            self.steps += 1
            return None, 0.0, False, {}

        def reset(self):
            self.resets += 1

    class FakeLiberoEnv:
        def __init__(self):
            self._env = Inner()
            self.task_id, self.task, self.task_description = 3, "t", "d"
            # LeRobot e581c1d, src/lerobot/sim/integrations/libero.py (read 2026-12-27): the counter starts at
            # episode_index (0 with one env); reset() uses _init_states[init_state_id % len] and THEN adds the
            # stride (n_envs, 1 here). Only the number of states matters to the hooks.
            self.init_state_id, self._init_states = 0, list(range(50))
            self._task_bddl_file = "/x/libero_10/t.bddl"

        def reset(self):
            self._env.reset()
            self.init_state_id += 1
            return {}, {"is_success": False}

        def step(self, action):
            _, reward, _, _ = self._env.step(action)
            is_success = self._env.check_success()  # LiberoEnv's one evaluation per step
            done = is_success  # LIBERO reports the frame the predicate holds as `done`
            if self_reset and done:
                self.reset()
            return {}, reward, done, False, {"done": done, "is_success": is_success}

    return FakeLiberoEnv


@contextlib.contextmanager
def _hooks_on(env_cls, recorder, vla_cls=None, vlm_cls=None, k_samples=1):
    """Installs the lerobot patches against env_cls, with lerobot itself faked out.

    vla_cls / vlm_cls replace the stub VLAFlowMatching / SmolVLMWithExpertModel when a test
    needs the policy patches to run against something that behaves like the real classes.
    """
    from redqueen import lerobot_hooks

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    fakes = {
        "lerobot.envs.libero": module("lerobot.envs.libero", LiberoEnv=env_cls),
        "lerobot.policies.smolvla.modeling_smolvla": module(
            "lerobot.policies.smolvla.modeling_smolvla",
            VLAFlowMatching=vla_cls or type(
                "VLAFlowMatching", (), {"sample_actions": lambda *a, **k: None})),
        "lerobot.policies.smolvla.smolvlm_with_expert": module(
            "lerobot.policies.smolvla.smolvlm_with_expert",
            SmolVLMWithExpertModel=vlm_cls or type(
                "SmolVLMWithExpertModel", (), {"forward": lambda *a, **k: None})),
    }
    saved = {k: sys.modules.get(k) for k in fakes}
    sys.modules.update(fakes)
    was_installed, was_k = lerobot_hooks._INSTALLED, lerobot_hooks._INSTALLED_K
    lerobot_hooks._INSTALLED = False
    try:
        lerobot_hooks.install(recorder, k_samples=k_samples)
        yield
    finally:
        lerobot_hooks._INSTALLED, lerobot_hooks._INSTALLED_K = was_installed, was_k
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def test_hooks_let_a_success_hold_instead_of_ending_the_episode(tmp_path):
    """LIBERO reports the first success frame as `done`, so terminating on `done` ends the
    episode one step after the predicate fires. The hold then never reaches 2 and stable
    success is unreachable rather than rare, which reads as a flat 0% instead of a bug."""
    from redqueen.recorder import EpisodeRecorder

    # One value per predicate evaluation: reset takes the first, then four steps miss and
    # three in a row hold. Re-evaluating the predicate per step would shift every index.
    env_cls = _fake_libero_env(self_reset=False, script=[False] * 5 + [True] * 3)
    rec = EpisodeRecorder(tmp_path, {"run": "t"}, hold=3)
    with _hooks_on(env_cls, rec):
        env = env_cls()
        env.reset()
        for _ in range(12):
            _obs, _reward, terminated, _truncated, info = env.step(np.zeros(7))
            if terminated:
                break
        rec.finish()

    rows = [json.loads(x) for x in open(tmp_path / "episodes.jsonl")]
    assert len(rows) == 1
    # Pre-fix this stopped at steps == 5 with stable_step None: the signature on the cluster.
    assert rows[0]["steps"] == 7 and rows[0]["stable_step"] == 6
    assert rows[0]["first_success_step"] == 4 and rows[0]["success"]
    assert not rows[0]["holding"] and rows[0]["valid"]
    assert env._env.resets == 1, "the predicate must not reset the episode"
    assert info["raw_success"] and info["is_success"]


def test_hooks_refuse_a_lerobot_revision_that_resets_inside_step(tmp_path):
    """A reset inside step() throws away the state the hold measures and cannot be undone,
    so it has to stop the run rather than quietly score every episode a failure."""
    from redqueen.recorder import EpisodeRecorder

    env_cls = _fake_libero_env(self_reset=True, script=[False] * 2 + [True] * 5)
    rec = EpisodeRecorder(tmp_path, {"run": "t"}, hold=3)
    with _hooks_on(env_cls, rec):
        env = env_cls()
        env.reset()
        with pytest.raises(RuntimeError, match="resets on termination"):
            for _ in range(12):
                env.step(np.zeros(7))
