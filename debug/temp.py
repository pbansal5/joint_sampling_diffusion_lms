from transformers import AutoTokenizer, AutoModel
import torch 
import json 
from tqdm import tqdm 
import torch.nn.functional as F
from Dream_LtoR.drafter_dream import DrafterModel


model_name = '/work/09883/parikshitb52/vista/diffusion/EAGLE/Dream_LtoR'
pretrained = '/scratch/09883/parikshitb52/diffusion/eagle/results/gsm8k/dream_20250805_085956/final_model'
# save_path = '/scratch/09883/parikshitb52/diffusion/eagle/results/gsm8k/dream_20250805_085956/save_model'
# pretrained = '/scratch/09883/parikshitb52/diffusion/eagle/results/gsm8k/dream_20250805_085956/save_model'

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print ("loaded tokenizer")
model = AutoModel.from_pretrained(model_name, trust_remote_code=True).cuda().eval()
print ("loaded model")
draft_model = DrafterModel.from_pretrained(pretrained, trust_remote_code=True).cuda().eval()
print ("loaded draft model")

# draft_model.bigger_model.lm_head.weight = model.lm_head.weight
# draft_model.save_pretrained(save_path)

# print (draft_model.bigger_model.lm_head.weight)
# print (draft_model.bigger_model.model.embed_tokens.weight)

# exit()

path = '/work/09883/parikshitb52/vista/diffusion/EAGLE/evaluation/raw_generations/gsm8k_cot_zeroshot_train/__work__09883__parikshitb52__vista__diffusion__EAGLE__Dream-LtoR/samples_gsm8k_cot_zeroshot_train_2025-07-25T22-19-02.875206.jsonl'

with open(path, "r") as f:
    data = [json.loads(line) for line in tqdm(f)]
prompts = ['<|beginoftext|>'+x["arguments"]['gen_args_0']['arg_0'] for x in data][:1]
responses = [x["resps"][0][0] for x in data][:1]

# prompt = "<|beginoftext|>Q: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?\nA: Let's think step by step."
# response = " In April, Natalia sold clips to 48 of her friends. In May, she sold half as many clips as in April, so she sold 48 / 2 = 24 clips in May. Therefore, Natalia sold 48 + 24 = 72 clips altogether in April and May.\nThe answer: 72."
# print (tokenizer.encode(" In April"))
# print (tokenizer.encode("In April"))
# print (tokenizer.encode("step. In April"))

prompts = ["<|beginoftext|>Q: Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?\nA: Let's think step by step."]
responses = [" In"]

print (model.lm_head.weight)
print (model.model.embed_tokens.weight)

print (draft_model.bigger_model.lm_head.weight)
print (draft_model.bigger_model.model.embed_tokens.weight)

exit()
correct,incorrect = 0,0
for i,(prompt, response) in enumerate(zip(prompts,responses)):
    tokenized_prompt = tokenizer.encode(prompt)
    tokenized_response = tokenizer.encode(response)
    for j in range(0,len(tokenized_response)):
        response_masking = [tokenizer.mask_token_id for _ in range(128)]
        response_masking[:j] = tokenized_response[:j]
        input_ids = [tokenized_prompt + response_masking]
        outputs = model(input_ids = torch.tensor(input_ids,device='cuda'), output_hidden_states=True)
        draft_outputs, draft_logits = draft_model.get_bm_features(torch.tensor(input_ids,device='cuda'))
        draft_outputs = torch.cat([draft_outputs[:,1:], draft_outputs[:,:1]], dim=1)
        # draft_logits = model.lm_head(draft_outputs)
        # draft_logits = torch.cat([draft_logits[:,1:], draft_logits[:,:1]], dim=1)
        # preds = outputs.logits.argmax(dim=-1)[0]
        preds = model.lm_head(outputs.hidden_states[-1]).argmax(dim=-1)[0]
        draft_preds = draft_logits.argmax(dim=-1)[0]
        # preds = torch.cat([preds[:1],preds[:-1]],dim=0)[len(tokenized_prompt):]
        index = len(tokenized_prompt)+j-1
        # if (index>=len(tokenized_response)):
        #     continue
        # probs = F.softmax(outputs.logits,dim=-1)[0].detach().cpu()
        print (input_ids)
        print (">"*20)
        print (outputs.hidden_states[-1][0][index])
        print (">"*20)
        print (draft_outputs[0][index])
        print (">"*20)
        print (preds)
        print (">"*20)
        print (draft_preds)
        print (">"*20)
        print (tokenizer.decode(preds))
        print (">"*20)
        print (tokenizer.decode(draft_preds))
        print (">"*20)
        # print (tokenizer.decode(input_ids[0][index]), tokenizer.decode(preds[index]), float(probs[index][preds[index]]))
        # print (">"*20)
    #     if (int(preds[index]) == int(tokenized_response[index])):
    #         correct += 1
    #     else : 
    #         incorrect += 1
    # print (i, correct/(correct+incorrect))