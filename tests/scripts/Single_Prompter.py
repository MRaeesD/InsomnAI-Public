from io import BytesIO
from pathlib import Path
from typing import Optional

import fire
from termcolor import cprint

from models.datatypes import RawMediaItem, RawMessage, RawTextItem, StopReason
from models.llama3.generation import Llama3

import os
import torch
import csv

from tests.scripts.prompts import get_dialogs


def get_device():
    if "DEVICE" in os.environ:
        return os.environ["DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    elif torch.xpu.is_available():
        return "xpu"
    return "cpu"


def run_main(
    ckpt_dir: str,
    model: str,
    prompt: str,
    temperature: float,
    top_p: float,
    max_seq_len: int,
    max_batch_size: int,
    seed: int,
    trial: int,
    impairment: int,
    impairment_degree: float,
    layers_hash: str,
    date: str,
    time: str,
    impairment_layers: Optional[list[int]] = None,
    world_size: Optional[int] = None,
    quantization_mode: Optional[str] = None,
):

    generator = Llama3.build(
        ckpt_dir=ckpt_dir,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        world_size=world_size,
        quantization_mode=quantization_mode,
        seed=seed,
        device=get_device(),
        impairment=impairment,
        impairment_degree=impairment_degree,
        impairment_layers=impairment_layers,
    )

    dialogs = [
        [RawMessage(role="user", content=prompt)],    
    ]

    for dialog in dialogs:
        for msg in dialog:
            print(f"{msg.role.capitalize()}: {msg.content}\n")

        batch = [dialog]
        for token_results in generator.chat_completion(
            batch,
            temperature=temperature,
            top_p=top_p,
            max_gen_len=max_seq_len,
        ):
            result = token_results[0]
            if result.finished:
                break

            cprint(result.text, color="yellow", end="")
        print("\n")


def main():
    fire.Fire(run_main)


if __name__ == "__main__":
    main()