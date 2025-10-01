import time
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM

model_path = "Dream-org/Dream-v0-Instruct-7B"
# model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16, trust_remote_code=True).to("cuda").eval()
# set left padding
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, padding_side='left') 
tokenizer_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True, padding_side='left') 

# # messages = [[
# #     {"role": "user", "content": "Write a story that ends with 'Finally, Joey and Rachel get married.'"}
# # ],
# messages = [
#     [{"role": "user", "content": "Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep?"}]
#     ]

# text = '''<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nQ: Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep?\nA:<|im_end|>\n<|im_start|>assistant\n'''

# # inputs = tokenizer(text,return_tensors="pt", return_dict=True)

# # for x in inputs.input_ids:
# #     print (x, tokenizer_qwen.decode(x))
    
# inputs = tokenizer.apply_chat_template(
#     messages, return_tensors="pt", return_dict=True, add_generation_prompt=True, padding=True
# )
# for x in inputs.input_ids:
#     print (x, tokenizer_qwen.decode(x))

# input_ids = inputs.input_ids.to(device="cuda")
# attention_mask = inputs.attention_mask.to(device="cuda")
# attention_mask = torch.where(attention_mask == 0, 1e-6, 1e-6)

# output = model.diffusion_generate(
#     input_ids,
#     attention_mask=attention_mask,
#     max_new_tokens=256,
#     output_history=True,
#     return_dict_in_generate=True,
#     steps=256,
#     temperature=0.0,
#     top_p=1.0,
#     alg="entropy",
#     alg_temp=0.,
# )
# generations = [
#     tokenizer.decode(g[len(p) :].tolist())
#     for p, g in zip(input_ids, output.sequences)
# ]

# print("------")
# print(generations[0].split(tokenizer.eos_token)[0])
# # print("------")
# # print(generations[1].split(tokenizer.eos_token)[0])


# for x in  output.history[-10:]:
#     print (x[0].tolist())
#     print (tokenizer.decode(x[0].tolist()))
#     print (">"*20)

input_ids = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 48, 25, 350, 66630, 702, 
    10917, 438, 1657, 31912, 438, 52293, 13, 52293, 702, 220, 19, 3039, 438, 1657, 31912, 438, 16355, 13, 2585, 1657, 31912, 
    653, 350, 66630, 11, 52293, 11, 323, 16355, 614, 3786, 421, 16355, 702, 220, 17, 15, 31912, 5267, 32, 25, 151645, 198, 
    151644, 77091, 198, 2679, 16355, 702, 220, 17, 15, 31912, 11, 1221, 52293, 702, 220, 19, 3039, 438, 1657, 31912, 438, 16355,
    11, 773, 52293, 702, 220, 19, 353, 220, 17, 15, 284, 220, 23, 15, 31912, 624, 51, 66630, 702, 10917, 438, 1657, 31912, 438, 52293, 11, 773, 350, 66630, 702, 
    151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666, 151666]


# input_ids = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 51, 66630, 702, 10917, 438, 1657, 
#     31912, 438, 52293, 13, 52293, 702, 220, 19, 3039, 438, 1657, 31912, 438, 16355, 13, 2585, 1657, 31912, 653, 350, 66630, 11, 52293, 
#     11, 323, 16355, 614, 3786, 421, 16355, 702, 220, 17, 15, 31912, 30, 151645, 198, 151644, 77091, 198, 10061, 594, 1438, 1495, 279, 1995, 2661, 
#     1447, 9, 16355, 702, 220, 17, 15, 31912, 624, 9, 52293, 702, 220, 19, 3039, 438, 1657, 31912, 438, 16355, 11, 773, 52293, 702, 220, 19, 353, 
#     220, 17, 15, 284, 220, 23, 15, 31912, 624, 9, 350, 66630, 702, 10917, 438, 1657, 31912, 438, 52293, 11, 773, 350, 66630, 702, 220, 17, 353, 220, 
#     23, 15, 284, 220, 16, 21, 15, 31912, 382, 7039, 11, 1077, 594, 912, 705, 279, 1372, 315, 31912, 1817, 3283, 702, 1447, 71672, 25, 220, 17, 15, 31912, 
#     198, 4768, 45568, 25, 220, 23, 15, 31912, 198, 51, 66630, 25, 220, 16, 21, 15, 31912, 271, 7595, 1372, 315, 31912, 25, 220, 17, 15, 488, 220, 23, 15, 488, 
#     220, 16, 21, 15, 284, 220, 16, 15, 15, 488, 220, 16, 21, 15, 284, 220, 17, 21, 15, 271, 4416, 11, 279, 2790, 1372, 315, 31912, 350, 66630, 11, 52293, 11, 323, 
#     16355, 614, 3786, 374, 1124, 79075, 90, 17, 21, 15, 7810, 
#     151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643]

print ("Final Input Ids to reach ", tokenizer.decode(input_ids))
r = 0.5
temp = 1.0
mask_idx = 65
input_ids[mask_idx:] = [151666]*len(input_ids[mask_idx:])
input_ids = torch.tensor([input_ids]).long().cuda()
print ("Masked Input Ids to reach ", tokenizer.decode(input_ids[0].tolist()))

torch.manual_seed(0)


model_qwen = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B', torch_dtype=torch.float32).eval().requires_grad_(False).cuda()
model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float32, trust_remote_code=True).to("cuda").eval()

choice = 'marginal_sampled' # 'marginal_sampled' / 'masked' 

for _ in range(40) : 
    mask_idx = torch.where(input_ids[0] == 151666)[0][0]
    print ("mask_idx : ", mask_idx)

    with torch.amp.autocast('cuda',dtype=torch.float32):
        logits_diff = model(input_ids, 'full').logits

    marginal_sample = (logits_diff/temp).argmax(-1)
    marginal_input_ids = input_ids.clone()
    marginal_input_ids[0,mask_idx:] = marginal_sample[0,mask_idx-1:-1]

    with torch.amp.autocast('cuda',dtype=torch.float32):
        if (choice == 'marginal_sampled'):
            logits_ar = model_qwen(marginal_input_ids).logits
        elif (choice == 'masked'):
            logits_ar = model_qwen(input_ids).logits
    logits_ar = torch.cat([logits_ar,torch.zeros((logits_ar.shape[0],logits_ar.shape[1],logits_diff.shape[2]-logits_ar.shape[2])).cuda()],dim=-1)

    # noise = (torch.distributions.Gumbel(0, 1).sample(logits_diff.shape).to(logits_diff.device))

    logits_adaptive = r*logits_diff + (1-r)*logits_ar

    ar_sample = (logits_ar/temp).argmax(-1)
    adaptive_sample = (logits_adaptive/temp).argmax(-1)
    
    # print (logits_diff[0,mask_idx-1])
    # print (logits_ar[0,mask_idx-1])
    # print ('marginal ', tokenizer.decode(marginal_sample[0][mask_idx-1:mask_idx-1+10]))
    # print ('adaptive_sample ', tokenizer.decode(adaptive_sample[0][mask_idx-1:mask_idx-1+10]))
    # print ('ar_sample ', tokenizer.decode(ar_sample[0][mask_idx-1:mask_idx-1+10]))

    # input_ids[:,mask_idx] = marginal_sample[:,mask_idx-1]
    for i in range(64):
        if (i == 0) or (marginal_sample[0,mask_idx+i-1] == adaptive_sample[0,mask_idx+i-1]):
            # input_ids[:,mask_idx+i+1] = marginal_sample[:,mask_idx+i]
            input_ids[:,mask_idx+i] = marginal_sample[:,mask_idx+i-1]
        else : 
            break 

    print ("After step : ")
    print (tokenizer.decode(input_ids[0][61:].tolist()).split('<|mask|>')[0])
    print (">"*20)