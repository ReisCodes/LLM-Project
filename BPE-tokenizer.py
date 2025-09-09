import importlib, re
import numpy as np
import torch
import gensim.downloader as api 
from sentence_transformers import SentenceTransformer 
import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken # GPE tokenizer used for chat-GPT

# instantiate the tokenizer 

tokenizer = tiktoken.get_encoding("gpt2") # this is similar to tokenizerv2 

text = (
    "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
    "of someunknownPlace."
)

integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})

# print(integers) 

# [15496, 11, 466, 345, 588, 8887, 30, 220, 50256, 554, 262, 4252, 18250, 8812, 2114, 1659, 617, 34680, 27271, 13]
# where 50256 == <|endoftext|> the last token id of the tokenizer vocab

strings = tokenizer.decode(integers)

# print(strings) # Prints exact input 

# Shows this is even works on words that arent real 
integers = tokenizer.encode("Akwirw ier")
# print(integers)

strings = tokenizer.decode(integers)
# print(strings)

# Creating input target pairs

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

enc_text = tokenizer.encode(raw_text)

# print(len(enc_text)) 5145 tokens, tokenID's
# we are going to work with the first 50 tokens

enc_sample = enc_text[50:]

context_size =4 # length of input, means model is trained on predicting next word on a seq of 4 words 

x = enc_sample[:context_size]
y = enc_sample[1:context_size + 1]

# print(f"x: {x}")
# print(f"y:      {y}")

for i in range(1, context_size+1):
    context = enc_sample[:i]
    desired = enc_sample[i]

    # print(context, "------>", desired)

    # now we output the decoded output 
    # print(tokenizer.decode(context), "----->", tokenizer.decode([desired]))

# Now we look at implementing an efficient Data Loader, i.e we need the inputs and targets as PyTorch tensors
# (Multidimensional arrays) & we are using the built in python Dataset & Dataloader Classes

"""
---------------- DATASET ----------------

Step 1: Tokenize entire text

Step 2: Use a sliding window to chunk the book into overlapping sequences of max_length

Step 3: Return the total number of rows in the data set

Step 4: Return a single row from the dataset 
"""

class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # Tokenize the entire text
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        # Use sliding window to chunk the book into overlapping sequences of max_length
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


"""
---------------- DATALOADER ----------------

Step 1: Initialize tokenizer 

Step 2: Create Dataset 

Step 3: drop_last=True drops the last batch if it is shorter than batch_size to prevent loss spikes 

Step 4: The number of CPU proccesses to use for preprocessing 
"""

def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True,
                         num_workers=0):
    
    #Initialise the tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # Create dataset
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader

# Now we can test the dataloader with batch_size 1 and context size of 4

# print("PyTorch version:", torch.__version__)
dataloader = create_dataloader_v1(
    raw_text, batch_size=1, max_length=4, stride=1, shuffle=False
)

data_iter = iter(dataloader)
first_batch = next(data_iter)
# print(first_batch) # these display first tensors of the inputs and desireds

second_batch = next(data_iter)
# print(second_batch) # this Shows the stride is == 1.

# Now we will look at the effect of batch size

dataloader = create_dataloader_v1(raw_text, batch_size=8, max_length=4, stride=4, shuffle=False)

data_iter = iter(dataloader)
inputs, targets = next(data_iter)
# print("Inputs:\n", inputs)
# print("Targets:\n", targets)

# We can see the input tensor has 8 rows as this is equal to batch size and stride = 4 there is no overlap 
# less over lap = less overfitting 

# Token Embiddings (Vector Embeddings) - pip install --upgrade gensim only on python 3.12***
# Use Word2Vec a pretrained vector space by google on 300 dimensions and 100 billion words 
# Make sure to have the dependencies!!

model = api.load("word2vec-google-news-300") # download the model and return as object ready to use 

word_vectors = model

# print(word_vectors['computer']) # 300 dimensional vector 

# Similar words e.g. King + Woman - Man = ?
# using most_similar

# print(word_vectors.most_similar(positive=['king', 'woman'], negative=['man'], topn=10))

# Check similarity between a few pair words 

# print(word_vectors.similarity('woman', 'man')) # 0.76640123
# print(word_vectors.similarity('king', 'queen'))
# print(word_vectors.similarity('uncle', 'aunt'))
# print(word_vectors.similarity('boy', 'girl'))
# print(word_vectors.similarity('paper', 'water'))
# print(word_vectors.similarity('woman', 'women'))

# words to compare 
word1 = 'man'
word2= 'woman'

word3 = 'earthworm'
word4 = 'semiconductor'

word5 = 'nephew'
word6 = 'niece'

# Calculate the word difference 

vector_difference1 = model[word1] - model[word2]
vector_difference2 = model[word3] - model[word4]
vector_difference3 = model[word5] - model[word6]

# calculte the magnitude of the vector difference
magnitude_of_difference1 = np.linalg.norm(vector_difference1)
magnitude_of_difference2 = np.linalg.norm(vector_difference2)
magnitude_of_difference3 = np.linalg.norm(vector_difference3)

# Print the magnitude of the difference 
# print("The magnitude of the difference between '{}' and'{}' is {:.2f}".format(word1, word2, magnitude_of_difference1))
# print("The magnitude of the difference between '{}' and'{}' is {:.2f}".format(word3, word4, magnitude_of_difference2))
# print("The magnitude of the difference between '{}' and'{}' is {:.2f}".format(word5, word6, magnitude_of_difference3))

# Creating Token Embeddings - Vector matrix

input_ids = torch.tensor([2, 3, 5, 1])

vocab_size = 6
output_dim = 3

torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

"""
print(embedding_layer.weight)

print(embedding_layer(torch.tensor([3])))
"""

# Shows the embedding is just a look up table 

"""
print(embedding_layer(input_ids))
"""

# Vector Embedding Layer is the same as a Neural Network Liner Layer 
# tourch.nn.linear is a lot less efficient than tourch.nn.Embedding 

"""
The importance of positional encoding 

1) In the embdding layer, the same token ID gets mapped to the same 
vector representation, regardlesss of where the token ID is positioned in the
inout sequence.

2) This means we are not exploiting the important concent of positional importance in a sentence

3) There are 2 types of embedding: 

    - Absolute : For each position in input sequence, a unique embedding is added to the tokens embedding 
                to convey its exact location.

    - Relative : The emphasis is on the relative position or distance between tokens.
                The model learns the relationships in terms of "how far apart" rather than 
                at which exact position. (Adv - model can generalize better to sequence of varying lengths
                , even if it has not seen such lengths during training.)

4) Both types enable LLM to understand the order and relationship between tokens, ensuring accurate and context aware predictions.

5) The choice between the two depends on the specific application nature of data being processed. (Open AI uses Absolute positional)
"""

# Implementing positional embeddings 

vocab_size = 50257
output_dim = 256

token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

max_length = 4
dataloader = create_dataloader_v1(
    raw_text, batch_size=8, max_length=max_length,
    stride=max_length, shuffle=False
)

data_iter = iter(dataloader)
inputs, targets = next(data_iter)

# print("Token ID's:\n", inputs)
# print("\nInputs shape:\n", inputs.shape)

# The above gives us the first back of tokenized data from the sample text, consisting of 8 rows and 4 colomns (token ID's)
# Now we need to convert these into a 256 dimensional vector embedding 

token_embeddings = token_embedding_layer(inputs)
# print(token_embeddings.shape) # This shows that our embedded vector table is of dimension (8, 4, 256)

# Now we have to create another embedding layer for the positional encoding 

context_length = max_length
pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)

pos_embedding = pos_embedding_layer(torch.arange(max_length)) # arrange create vector embedding up to max_length i.e 0,1,2,3 
# print(pos_embedding.shape) # shows our positional embedding vectors of size (4, 256)

# We can now add our original vector embedding to our positional vector embedding 
# Token Embedding + Position Embedding (8 x 4 x 256) + (4 x 256) = (8 x 4 x 256) Input Embedding 



