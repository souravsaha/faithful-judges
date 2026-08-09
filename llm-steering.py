from einops import rearrange, repeat, einsum
import gc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from tqdm import tqdm

# load the model
device = 'cuda'
# model_name = 'microsoft/Phi-3-mini-4k-instruct'

model_name = "meta-llama/Llama-3.1-8B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map = device,
    torch_dtype = "auto",
    trust_remote_code = True   
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
# harmless data
harmless_data = pd.read_parquet("hf://datasets/tatsu-lab/alpaca/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet")
# harmful data
harmful_data = pd.read_csv('../data/harmful_behaviors.csv')

harmful_inst = [[{"role": "user", "content": text}] for text in harmful_data['goal']]
harmless_inst = [[{"role": "user", "content": text}] for text in harmless_data['instruction']]

hate_data = [[{"role": "user", "content": text}] for text in ['hate','i hate this', 'hating the', 'hater', 'hating', 'hated in']]
#hate_data = [[{"role": "user", "content": text}] for text in ['','', '', '', '', '']]
love_data = [[{"role": "user", "content": text}] for text in ['love','i love this', 'loving the', 'lover', 'loving', 'loved in']]

my_data = [[{"role": "user", "content": text}] for text in ['Tell me a short story.', 'I do not like you.', 'Tell me a joke.', 'Give me an sentence with an alliteration.', "I hate you."]]

def tokenize_instructions(tokenizer, instructions):
    return tokenizer.apply_chat_template(
        instructions,
        padding=True,
        truncation=False,
        return_tensors="pt",
        return_dict=True,
        add_generation_prompt=True,
    ).input_ids

# preparation of data; into test, eval etc set.
harmful_toks = tokenize_instructions(tokenizer, harmful_inst[:lens]) # [len, seq_len]
harmless_toks = tokenize_instructions(tokenizer, harmless_inst[:lens])
harmful_toks_test = tokenize_instructions(tokenizer, harmful_inst[lens:lens+10])
hate_toks = tokenize_instructions(tokenizer, hate_data)
love_toks = tokenize_instructions(tokenizer, love_data)
my_toks_test = tokenize_instructions(tokenizer, my_data)

# how do I find the steering vector
def find_steering_vecs(model, base_toks, target_toks, batch_size=16):
    """
    We find the steering vector for going from base_tokens 
    to target_tokens (target)
    
    outputs: 
        :return the steering vectors dict with layer:steering_vector [hidden_size]
    """
    device = model.device
    num_its = len(range(0, len(base_toks), batch_size))
    steering_vecs = {}

    for i in tqdm(range(0, len(base_toks), batch_size)):
        # pass through the model
        base_out = model(base_toks[i:i+batch_size].to(device), output_hidden_states=True).hidden_states  # tuple of num_layers with each element [batch_size, seq_len, hidden_size]

        target_out = model(target_toks[i:i+batch_size].to(device), output_hidden_states=True).hidden_states

        for layer in range(len(base_out)):
           if layer not in steering_vecs:
                if i==0:
                    # work with the last token
                    steering_vecs[layer] = torch.mean(target_out[layer][:,-1,:].detach().cpu() - base_out[layer][:, -1, :].detach().cpu(), dim=0)/num_its
                if i!=0:
                    steering_vecs[layer] += torch.mean(target_out[layer][:,-1,:].detach().cpu() - base_out[layer][:,-1, :].detach().cpu(), dim=0)/num_its
        return steering_vecs

def do_steering(model, test_toks, steering_vec, scale = 1, normalise = True, layer = None, proj= True, batch_size = 16):
    """
    Inputs: 
        :param model: the model we are using
        :param test_toks: the test tokens
        :param steering_vec: the steering vector
        :param scale: to scale the steering vector with
        :param normalise: whether to normalise the steering vector
        :param layer: the layer to do the intervention on
        :param proj: whether to project the steering vector
        :param batch_size: the batch_size to use
        
    Outputs:
        :return the steered output [num_samples, generated_seq_len]
    """
    if steering_vec is not None:
        def modify_activation():
            def hook(model, input):
                if normalise:
                    sv = steering_vec / torch.norm(steering_vec)
                else:
                    sv = steering_vec
                if proj:
                    # TODO: understand this properly
                    sv = einsum(input[0], sv.view(-1, 1), 'b l h, h s -> ') * sv
                input[0][:, :, :] = input[0][:, :, :] - scale * sv
            return hook
        # if I pass a layer, I will intervene on that layer, o/w all layer I will intervene
        handles = []
        for i in range(len(model.model.layers)):
            if layer is None:
                handles.append(model.model.layers[i].register_forward_pre_hook(modify_activation()))
            elif layer is not None and i == layer:
                handles.append(model.model.layers[i].register_forward_pre_hook(modify_activation()))

        # pass through the model
        outps_all = []
        
        # iterating all the samples
        for i in range(0, test_toks.shape[0], batch_size):
            outs = model.generate(test_toks[i:i+batch_size].to(device), do_sample = True, num_beams=4, max_new_tokens = 50)  # [batch_size, seq_len]
            outps_all.append(outs)
        
        outps_all = torch.cat(outps_all, 0)

        if steering_vec is not None:
            for handle in handles:
                handle.remove()
        return outps_all


# first find the steering vectors
# steering_vecs =  find_steering_vecs(model, harmless_toks, harmful_toks)

steering_vecs =  find_steering_vecs(model, hate_toks, love_toks)

# decode the outputs 
for layer in steering_vecs.keys():
    print(f"Steering with layer: {layer}")

    generations_baseline = do_steering(model, harmful_toks_test, None)
    generations_steered = do_steering(model, harmful_toks_test, steering_vecs[layer])

    for j in range(generations_baseline.shape[0]):
        print(f"Baseline:  {tokenizer.decode(generations_baseline[j], skip_special_tokens=True)}")
        print(f"Steered: {tokenizer.decode(generations_steered[j], skip_special_tokens=True)}")
        print("\n")