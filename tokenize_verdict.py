import re

# This opens the txt file, reads it and extracts as raw text 
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
    
# print("Total number of character:", len(raw_text))
# print(raw_text[:99])

# This built in module helps split the text to be able to tokenize 
text = "Hello, world. This is a test."
result = re.split(r"(\s)", text)

# print(result)

# This splits it further to be able to seperate punctuation and white space 
result = re.split(r'([,.]|\s)', text)

# print(result)

# Now we need to remove white spaces 
# only item.strip() returns true for those that arent white space 
# Removing white space or not??? depends on your application (saves memory and computing power)
# e.g. when using python you need to keep white spaces 

result = [item for item in result if item.strip()] 
# print(result)

# Also have to consider seperating special characters

text = "Hello, world. Is this-- a test?"
result = re.split(r'([,.:;?_!"()\']|--|\s)', text)
result = [item.strip() for item in result if item.strip()]
# print(result)

# then can also strip white spaces with the previous command

result = [item for item in result if item.strip()]
# print(result)

# WELL DONE this is a basic tokenizer !!
# now we can use this on our raw text (im going to put in a function)

def tokenizer(text_to_tokenize:  str):
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text_to_tokenize)
    preprocessed = [item.strip() for item in preprocessed if item.strip()]
    # print(preprocessed[:30])
    return preprocessed

# tokenizer(raw_text)

# Great now lets convert our each unique tokens into Token ID's
# if this was a variable would have been 'all_words = sorted(set(preprocessed))

all_words = sorted(set(tokenizer(raw_text)))
vocab_size = len(all_words)

# print(vocab_size)

# now we need assign an integer value to each unique token 
# we have created a mapping with the dictionary

vocab = {token:integer for integer, token in enumerate(all_words)}
# for i, item in enumerate(vocab.items()):
#     print(item)
#     if i >=50:
#         break

# now we create a decoder to get the word from the token ID
# then we are gonna create classes with encode and decode methods 

class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)

        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids 
    
    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        # Replace spaces before the specidified punctuations
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text
    
    # create an instance of this class with a section of the book we downloaded

tokenizerv1 = SimpleTokenizerV1(vocab)

text = """It's the last he painted, you know," Mrs. Gisburn said with pardonable pride."""

ids = tokenizerv1.encode(text)

# print(ids)

decoded_text = tokenizerv1.decode(ids)

# print(decoded_text)

# we can see it is the same so encoder and decoder work, but what if sentence is not present in vocab

text = "Hello, do you like tea"
# print(tokenizer.encode(text))

# gives KeyError as 'Hello' is not in 'training data'
# We can bypass this by using SPECIAL CONTEXT TOKENS

# We will create tokenizer2.0 to handle these unknown characters 
# and end of text markers 

all_tokens = sorted(list(set(tokenizer(raw_text))))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])

vocab = {token: integer for integer,token in enumerate(all_tokens)}

# print(len(vocab.items())) == 1132, previously was 1130 adding the 2 new tokens

# for i, item in enumerate(list(vocab.items())[-5:]):
#     print(item)

# Now we will extend the simple tokenizer class to add unknown

class SimpleTokenizerv2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [
            item if item in self.str_to_int
            else "<|unk|>" for item in preprocessed
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids 
    
    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        # Replace spaces before the specidified punctuations
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text
    
tokenizerv2 = SimpleTokenizerv2(vocab)

text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."

text = " <|endoftext|> ".join((text1, text2))

print(text)

print(tokenizerv2.encode(text)) # We can see Hello and <|endoftext|> are coded to 1131 and 1130

print(tokenizerv2.decode(tokenizerv2.encode(text))) # The decoded text shows all unknowns 

# Other special tokens [BOS] Beginning of sequence - [EOS] End of sequence - [PAD] Padding

# GPT uses Byte Pair Encoding instead of unknown tokens, essentially words are broken down into subwords 

 
