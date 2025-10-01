import torch
# from Dream_LtoR.drafter_dream import DrafterModel
import transformers

# path = '/scratch/09883/parikshitb52/diffusion/eagle/results/gsm8k/dream_20250805_085956/final_model'
# print (DrafterModel.from_pretrained(path))

# def first_occurrence(x, value):
#     mask = (x == value)
#     idxs = torch.arange(x.size(1), device=x.device).expand_as(x)
#     idxs_masked = torch.where(mask, idxs, torch.full_like(x, x.size(1)))
#     return idxs_masked.min(dim=1).values  # (B,)

# def first_occurrence_fast(x, value):
#     matches = (x == value)
#     idxs = torch.arange(x.size(1), device=x.device).unsqueeze(0)
#     print (matches.float() * (idxs + 1))
#     return torch.argmax(matches.float() * (idxs + 1), dim=1) - 1

# x = torch.tensor([[1,1,1,2,2,2,3,3,3],[1,1,1,2,2,2,3,3,3]])
# print (first_occurrence(x,3))

# tokens = [151665,  26386,    301,  17680,  28137,     11,  26386,    301,   2085,
#           8008,    271,   1986,    572,    358,   6139,    311,   4332,    847,
#           4522,    315, 151847,   2085,  28137,    311,    279,   1874,     13,
#           1084,   5610,    279,   2701,  28117,    311,   1430,    311,   1281,
#          11464,   1128,    374,   8791,    553,    279,   4158,  11893,   1922,
#            315,    279,    821,     13,    576,   8760,    315,  10136,   2085,
#            374,   9981,    979,   3330,    518,    279,  13716,   2942,    323,
#            293,  20561,  38426,    315,  82504,  13530,     13,   4102,   1096,
#           5646,   1447,    220,    220,     16,     13,  36824,   5461,    315,
#          77178,  66950,    315,  82504,  13530,    198,    220,    220,     17,
#             13,   1372,    315,  82504,  13530,    198,    220,    220,     18,
#             13,  77178,     35,    315,   3265,  37611,   6716,    320,  12555,
#            582,   1366,    311,    387,    803,   1075,    340,    220,    220,
#             19,     13,  78005,   1948,  49825,    323,   4158,  11893,   1922,
#            198,    220,    220]

# tokens = [576, 2025, 1030, 220, 21, 15, 30472, 304, 279, 1156, 2254, 11, 773, 279, 1372, 315, 30472, 304, 279, 2086, 2254, 572, 220, 21, 15, 353, 220, 18, 284, 220, 16, 23, 15, 13, 576, 1372, 315, 30472, 1221, 11046, 553, 220, 18, 15, 13384, 892, 279, 1852, 3166, 438, 220, 16, 23, 15, 353, 220, 15, 13, 18, 15, 284, 220, 20, 19, 2686, 30472, 304, 279, 2086, 2254, 13, 2055, 279, 2025, 594, 30472, 304, 279, 4843, 2254, 572, 220, 16, 23, 15, 481, 220, 20, 19, 284, 220, 16, 17, 21, 13, 758, 2790, 11, 279, 2025, 1030, 220, 21, 15, 488, 220, 16, 23, 15, 488, 220, 16, 17, 21, 284, 220, 18, 21, 21, 30472, 13, 576, 4226, 374, 220, 18, 21, 152050]
tokens0 = [11,  27749, 151666, 151666]
tokens1 = [11,  27749, 11, 151666]
tokens2 = [11,  27749, 26266, 151666]
tokenizer = transformers.AutoTokenizer.from_pretrained('Dream-org/Dream-v0-Instruct-7B', trust_remote_code=True)
messages = [
    # {"role": "system", "content": "You are a friendly chatbot."},
    {"role": "user", "content": "How are you today?"},
    # {"role": "assistant", "content": "I'm doing great, thanks for asking!"},
    # {"role": "user", "content": "Tell me a joke."},
]
# formatted_chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
# print(formatted_chat)
# '''<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>'''

messages = [[{"role": "user", "content": 'hi i am parikshit'}],
[{"role": "user", "content": 'hi i am sukriti'}],
[{"role": "user", "content": 'hi i am shalu'}]]

# print (tokenizer.apply_chat_template(messages, add_generation_prompt=True))
# print (tokenizer(messages))
# print (tokenizer.decode([151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 6023, 600, 1079, 1346, 1579, 40053, 151645, 198]))

# tokenizer = transformers.AutoTokenizer.from_pretrained('Dream-org/Dream-v0-Base-7B', trust_remote_code=True)
# tokenizer_qwen = transformers.AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B', trust_remote_code=True)
# print(tokenizer.decode(tokens0))
# print(tokenizer.decode(tokens1))
# print(tokenizer.decode(tokens2))
# print(tokenizer_qwen.decode(tokenizer.encode("Hi I am Parikshit Bansal")))
# print(tokenizer_qwen.decode(tokens2))
# for j in tokens2:
#     try : 
#       k = tokenizer.decode(j)
#       print (j,k)
#     except : 
#       print (j)
      
import datasets

a = datasets.load_dataset('meta-math/MetaMathQA')['train']
queries = a['query']
unique_queries = list(set(queries))
unique_messages = [[{"role": "user", "content": x}] for x in unique_queries][:4]
print (unique_messages)
messages = tokenizer.apply_chat_template(unique_messages, add_generation_prompt=True, tokenize=False)
# print (messages)
tokenized = tokenizer(messages)
# print (tokenized)

import torch 

tokenized = torch.nn.utils.rnn.pad_sequence([torch.LongTensor(x) for x in tokenized.input_ids], batch_first=True, padding_value=tokenizer.pad_token_id)
print ([tokenizer.decode(tokenized[i], skip_special_tokens=True) for i in range(len(tokenized))])