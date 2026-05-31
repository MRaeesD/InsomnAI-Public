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
    dataset: str,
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
    questions_csv_path: str,
    output_csv_path: str,
    impairment_layers: Optional[list[int]] = None,
    world_size: Optional[int] = None,
    quantization_mode: Optional[str] = None,
):
    if questions_csv_path is None:
        cprint("No dataset was selected", "red")
        exit(1)
    if output_csv_path is None:
        cprint("No output path was specified", "red")
        exit(1)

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

    dialogs = get_dialogs(questions_csv_path, dataset)
    
    for dialog in dialogs:

        response = " "
        prompt = " "
        messages = dialog['messages']
        key = dialog['key']

        for msg in messages:
            print(f"{msg.role.capitalize()}: {msg.content}\n")
            prompt += f"{msg.role.capitalize()}: {msg.content}\n"

        batch = [messages]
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
            response += result.text
        print("\n")

        # Store the response in another CSV file
        with open(output_csv_path, "a", newline='', encoding='utf-8') as out_csvfile:
            writer = csv.writer(out_csvfile)
            # Write header if file is empty
            if out_csvfile.tell() == 0:
                writer.writerow(["Prompt", "Key", "Question", "Response", "Impairment", "Impairment Degree", "Impairment Layers", "Layer Hash", "Trial", "Model", "Dataset", "Temperature", "Top P", "Max Seq Len", "Max Batch Size", "Seed", "Date", "Time", "World Size", "Quantization Mode"])
            writer.writerow([prompt, key, msg.content, response, impairment, impairment_degree, impairment_layers, layers_hash, trial, model, dataset, temperature, top_p, max_seq_len, max_batch_size, seed, date, time, world_size, quantization_mode])

def main():
    fire.Fire(run_main)

if __name__ == "__main__":
    main()
