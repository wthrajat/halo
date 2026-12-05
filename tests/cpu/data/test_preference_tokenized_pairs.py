#!/usr/bin/env python3
"""DPO pairs stored as token ids (TRL's prompt_ids, chosen_ids and rejected_ids) reach the trainer as stored: the
script prep renders no chat template over them, as the trainer's own prep does not. Pairs that fork mid-turn, at a
single decision token, exist only in this form."""

from types import SimpleNamespace

import pytest
from datasets import Dataset, DatasetDict

from halo.data.pipeline.preferences import has_tokenized_pairs
from halo.entrypoints import data_setup
from halo.trainers.preference.dpo import DistributedDPOTrainer

ROWS = [
    {"prompt_ids": [5, 6, 7], "chosen_ids": [8, 9], "rejected_ids": [10]},
    {"prompt_ids": [5, 6], "chosen_ids": [11], "rejected_ids": [12, 13]},
]
COLUMNS = DistributedDPOTrainer.TOKENIZED_PAIR_COLUMNS


def _prepare(monkeypatch, tmp_path, *, generate: bool, columns: tuple[str, ...]):
    prepared = {}
    monkeypatch.setattr(data_setup, "log_script_dataset_examples", lambda datasets, *_: prepared.update(datasets))
    args = SimpleNamespace(
        tools_field=None, reasoning_effort_field=None, generate_eval_examples=generate, num_eval_examples=1
    )
    training_config = SimpleNamespace(dataset_num_proc=None, output_dir=str(tmp_path), report_to=["none"])
    splits = DatasetDict(train=Dataset.from_list(ROWS), test=Dataset.from_list(ROWS[:1]))
    data_setup.prepare_script_preference_data(
        args,
        training_config,
        splits,
        tokenizer=None,
        is_vlm_data=False,
        generation_max_prompt_length=None,
        tokenized_pair_columns=columns,
    )
    return prepared


def test_the_dpo_trainer_names_the_columns_its_collator_reads():
    assert COLUMNS == ("prompt_ids", "chosen_ids", "rejected_ids")


def test_token_id_pairs_pass_the_script_prep_unchanged(monkeypatch, tmp_path):
    prepared = _prepare(monkeypatch, tmp_path, generate=False, columns=COLUMNS)

    assert prepared["train"].to_list() == ROWS
    assert prepared["test"].to_list() == ROWS[:1]


def test_token_id_pairs_refuse_generated_eval_examples(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="generate_eval_examples"):
        _prepare(monkeypatch, tmp_path, generate=True, columns=COLUMNS)


def test_a_split_holds_tokenized_pairs_only_with_every_column():
    dataset = Dataset.from_list(ROWS)

    assert has_tokenized_pairs(dataset, COLUMNS)
    assert not has_tokenized_pairs(dataset.remove_columns("rejected_ids"), COLUMNS)
    assert not has_tokenized_pairs(dataset, ())
    assert not has_tokenized_pairs(None, COLUMNS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
