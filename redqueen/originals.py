"""The 40 original LIBERO tasks inside LIBERO-plus, for E0.

LIBERO-plus holds their task files and start states but registers only the perturbed variants.
`register_original_tasks` puts a suite's 10 originals in place of its variants, in this process only. Task i of
the originals and variant i of the same suite are different scenarios with the same (suite, index), so every
script that looks rows up as variants calls `refuse_original_tasks` first.
"""
from __future__ import annotations

from pathlib import Path

from redqueen.language import base_task, clean_instruction

# Stock LIBERO's order (Lifelong-Robot-Learning/LIBERO, libero_suite_task_map.py), so index i is stock task i.
# Written out because LIBERO-plus's task folders also hold "<name> copy.bddl" files.
ORIGINAL_TASKS: dict[str, tuple[str, ...]] = {
    "libero_spatial": tuple(f"pick_up_the_black_bowl_{where}_and_place_it_on_the_plate" for where in (
        "between_the_plate_and_the_ramekin", "next_to_the_ramekin", "from_table_center", "on_the_cookie_box",
        "in_the_top_drawer_of_the_wooden_cabinet", "on_the_ramekin", "next_to_the_cookie_box", "on_the_stove",
        "next_to_the_plate", "on_the_wooden_cabinet")),
    "libero_object": tuple(f"pick_up_the_{what}_and_place_it_in_the_basket" for what in (
        "alphabet_soup", "cream_cheese", "salad_dressing", "bbq_sauce", "ketchup", "tomato_sauce", "butter",
        "milk", "chocolate_pudding", "orange_juice")),
    "libero_goal": (
        "open_the_middle_drawer_of_the_cabinet", "put_the_bowl_on_the_stove",
        "put_the_wine_bottle_on_top_of_the_cabinet", "open_the_top_drawer_and_put_the_bowl_inside",
        "put_the_bowl_on_top_of_the_cabinet", "push_the_plate_to_the_front_of_the_stove",
        "put_the_cream_cheese_in_the_bowl", "turn_on_the_stove", "put_the_bowl_on_the_plate",
        "put_the_wine_bottle_on_the_rack"),
    "libero_10": (
        "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
        "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
        "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
        "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
        "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
        "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
        "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
        "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
        "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it"),
}


def register_original_tasks(suite: str) -> None:
    """Replaces the suite's variants with its original tasks in LIBERO's in-memory registry.

    Imports LIBERO. Must be called before the benchmark is instantiated, which is where the task list is read.
    """
    if suite not in ORIGINAL_TASKS:
        raise ValueError(f"no original tasks for suite {suite!r}; known: {', '.join(ORIGINAL_TASKS)}")
    import libero.libero.benchmark as bench
    from libero.libero import get_libero_path

    names = ORIGINAL_TASKS[suite]
    kinds = (("bddl_files", ".bddl"), ("init_states", ".pruned_init"))
    paths = [Path(get_libero_path(key)) / suite / f"{name}{suffix}" for key, suffix in kinds for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} file(s) of the original {suite} tasks are missing: "
                                + ", ".join(missing))
    # The instruction comes from the file name, as in stock LIBERO.
    bench.task_maps[suite] = {
        name: bench.Task(name=name, language=clean_instruction(name), problem="Libero", problem_folder=suite,
                         bddl_file=f"{name}.bddl", init_states_file=f"{name}.pruned_init")
        for name in names}
    # LIBERO-plus's orders index its thousands of variants: every one becomes stock order.
    bench.task_order_dict[suite] = [list(range(len(names))) for _ in bench.task_order_dict[suite]]
    got = [t.name for t in bench.get_benchmark_dict()[suite]().tasks]
    if got != list(names):
        raise RuntimeError(f"LIBERO's {suite} benchmark did not take the original tasks: it lists {len(got)} "
                           f"tasks, first {got[:1]}")


def refuse_original_tasks(rows: list[dict], where: object) -> None:
    """Stops a script that would look an original-tasks row up as a variant.

    Rows without the field were written before it existed and are variants.
    """
    for row in rows:
        if row.get("original_tasks"):
            raise ValueError(
                f"{where}: {row.get('suite')} task_index {row.get('task_index')} is one of the original LIBERO tasks "
                "(original_tasks), not a LIBERO-plus variant: this script looks rows up as variants and would "
                "mislabel them")


def original_numbers(suite: str = "libero_10") -> dict[str, int]:
    """{base task (language.base_task): 0-based number of the original LIBERO task}, so that a variant can be
    named by the number of the task it was made from.
    """
    return {base_task(name): i for i, name in enumerate(ORIGINAL_TASKS[suite])}
