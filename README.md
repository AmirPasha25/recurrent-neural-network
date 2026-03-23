# Recurrent Neural Network

ANN: Artificial Neural Network, this is for tabluar data.CNN: Convolutional Neural Network, this is for image data.RNN: This is for sequential data.TRANSFORMERS: Transformers is designed for sequence to sequence data processing. Input is in squence and output is also is in sequence.Example: Translation, Question & Answer, Text Summarization

---

RNN: 1. RNN process the data word by word, we cannot parallelize, training becomes slower for longer text. For 100 words, it must do 100 steps in order. 2. Long Term memory problem, RNN forgets earlier word, Even LSTM, GRU improved it but they are not perfect. "The Movie that i watched last year which was directed by ..." Here RNN struggles to connect "Movie" with "Directed" 3. Gradient Issues, Vanishing and exploding gradient issues. Hard to train deep sequence models.

LSTM (Long Short-Term Memory): 1. Processes sequence step-by-step like RNN → still not parallelizable, so training is slow for long sequences. Even though it’s better than vanilla RNN, it still goes token by token. 2. Better at handling long-term dependencies using gates (input, forget, output), but still not perfect. For very long sentences, it can still lose earlier context. 3. More complex architecture → higher computation cost compared to simple RNN. More parameters = slower training and harder tuning.

GRU (Gated Recurrent Unit): 1. Same sequential processing as RNN/LSTM → cannot parallelize, still slow for long sequences. 2. Uses fewer gates (reset + update) → simpler than LSTM, but slightly less expressive. Works well in many cases but may struggle with very complex dependencies.3. Performs better than RNN and sometimes similar to LSTM, but still limited in capturing very long-range relationships.

---

RNN (Recurrent Neural Network)

1.  RNN (Vanilla RNN)
    -   Has only one hidden state
    -   No control over what to keep or forget
        -   Update rule is simple:
            -   New hidden state = function(previous state + current word)Problem:
            -   It blindly updates memory
            -   Cannot decide: what to remembe what to forget
            -   That’s why: Forgets long context• Suffers from vanishing gradient

---

2.  LSTM (Long Short-Term Memory)
    -   Introduces controlled memory using gates
        -   It has 3 main gates:
            -   1.  Forget Gate → what to remove from memory
            -   2.  Input Gate → what new info to store
            -   3.  Output Gate → what to send forward

Also has: • Cell state (long-term memory) → key improvement

What makes LSTM different:

-   It selectively remembers and forgets
-   Keeps important info for long sequences
-   👉 Example: “The movie that I watched last year…”
-   LSTM can keep “movie” in memory for longDownside:
-   Heavy computation (more gates, more parameters)

---

3.  GRU (Gated Recurrent Unit)
    -   👉 Simplified version of LSTM
    -   Only 2 gates:
        -   Update Gate → combines input + forget behavior.
        -   Reset Gate → controls how much past to ignore
        -   No separate cell state:• Hidden state itself acts as memory

---

TRAINING PIPELINE:

Summary: During training, I first convert the sentence into tokens and then into embeddings.Instead of feeding the entire paragraph as one block, I create input‑output pairs where the model learns to predict the next word given previous words.The model processes the sequence step by step, updating its internal state at each word.At every step, it predicts the next word and compares it with the actual word to compute loss.Using backpropagation through time, the model updates its weights across the sequence.During inference, I provide a partial sentence, and the model processes it sequentially to predict the most probable next word.

---

# RNN - ARCHITECTURE

👉 Sentence: **"I love AI"**

**NOTE:** Hidden state stores the accumulated information from the sequence up to the current time step, not the entire training data.

---

## ⚙️ What RNN Contains

Hidden state update hₜ = tanh(Wₓ xₜ + Wₕ hₜ₋₁ + bₕ)

Output logits yₜ = Wᵧ hₜ + bᵧ

Softmax probabilities ŷₜ = softmax(yₜ)

At each step:

-   xₜ → current word embedding 
    
-   hₜ₋₁ → previous hidden state (memory) 
    
-   hₜ → new hidden state 
    
-   yₜ → output logits 
    
-   ŷₜ → output probabilities after softmax
    

👉 Same weights used at every step:

-   Wₓ → input-to-hidden weights 
-   Wₕ → hidden-to-hidden weights 
-   Wᵧ → hidden-to-output weights 
-   bₕ → hidden bias 
-   bᵧ → output bias

For simplicity here, we take:

-   bₕ = 0 
-   bᵧ = 0

---

## Example: "I love AI"

-   Step 1 → **"I"** 
-   Step 2 → **"love"** 
-   Step 3 → **"AI"**

At each step, the RNN computes:

-   xₜ: embedding of current word 
-   hₜ₋₁: previous hidden state (its memory so far) 
-   hₜ: new hidden state (updated memory) 
-   yₜ: output logits for next-word prediction 
-   ŷₜ: probability distribution over vocabulary

---

## First understand what t means

t is the current time step / current word position

---

## Understand how it processes hₜ₋₁

hₜ₋₁ is a vector summarizing everything the model has seen up to the **previous** word

-   h₀ = zero vector (no memory yet)

Examples:

-   After reading **"I"** → h₁ = memory of "I" 
-   After reading **"love"** → h₂ = memory of "I love" 
-   After reading **"AI"** → h₃ = memory of "I love AI"

---

## Do you think it is storing like this?

hₜ = [embedding(word1), embedding(word2), ..., embedding(wordₜ)]

**NO! It is not**

This vector:

-   does not contain the embeddings directly 
-   does not store words individually 
-   does not grow in size as the sentence gets longer

Instead:

-   fixed-size vector 
-   compressed summary of all past words

---

## Hidden State Update

At each step:

hₜ = tanh(Wₓ·xₜ + Wₕ·hₜ₋₁ + bₕ)

This means:

-   take previous summary 
-   mix with current word embedding 
-   produce new summary

---

## Output

At each step:

yₜ = Wᵧ·hₜ + bᵧ 

ŷₜ = softmax(yₜ)

---

## 🔥 Now Actual RNN Processing

---

## Paragraph (3 sentences)

"I love AI. I love pizza. You love AI"

---

## 🧠 Step 0: Vocabulary

[I, love, AI, pizza, You]

I=0, love=1, AI=2, pizza=3, You=4

---

## 🔢 Step 1: Embeddings

I = [1, 0, 0]   
love = [0, 1, 0]   
AI = [0, 0, 1]   
pizza = [1, 1, 0]   
You = [0, 1, 1] 

x₁ = [1, 0, 0]   
x₂ = [0, 1, 0]   
x₃ = [0, 0, 1] 

---

## ⚙️ Step 2: Weights

Wₓ =  
[0.5, 0.1, 0.2   
0.0, 0.3, 0.4   
0.2, 0.1, 0.3]

Wₕ =  
[0.1, 0.2, 0.0   
0.0, 0.1, 0.3   
0.2, 0.0, 0.1]

Wᵧ =  
[0.2, 0.1, 0.0   
0.1, 0.3, 0.2   
0.0, 0.2, 0.4   
0.3, 0.1, 0.2   
0.1, 0.0, 0.3]

---

## 🔹 t = 1

x₁ = [1,0,0]   
h₀ = [0,0,0]

Wₓ·x₁ = [0.5,0.0,0.2]   
Wₕ·h₀ = [0,0,0]

h₁ = tanh([0.5,0.0,0.2]) ≈ [0.46,0.0,0.197]

---

### Output y₁

Output logits yₜ = Wᵧ hₜ + bᵧ

Softmax probabilities ŷₜ = softmax(yₜ)

I = 0.092   
love = 0.085   
AI = 0.0788   
pizza = 0.178   
You = 0.105 

Softmax → pizza highest 

Prediction = pizza   
True = love   
Loss = high 

---

## 🔹 t = 2

x₂ = [0,1,0]   
h₁ = [0.46,0.0,0.197]

Wₓ·x₂ = [0.1,0.3,0.1]   
Wₕ·h₁ = [0.0462,0.0591,0.1121]

Add = [0.1462,0.3591,0.2121]

h₂ = tanh(...) ≈ [0.145,0.344,0.209]

---

### Output y₂

Output logits yₜ = Wᵧ hₜ + bᵧ

Softmax probabilities ŷₜ = softmax(yₜ)

I = 0.063   
love = 0.159   
AI = 0.152   
pizza = 0.119   
You = 0.077 

Softmax → love highest 

Prediction = love   
True = AI   
Loss = high 

---

## 🔹 t = 3

x₃ = [0,0,1]   
h₂ = [0.145,0.344,0.209]

Wₓ·x₃ = [0.2,0.4,0.3]   
Wₕ·h₂ = [0.0833,0.0971,0.0499]

Add = [0.2833,0.4971,0.3499]

h₃ = tanh(...) ≈ [0.276,0.460,0.336]

---

## 🔹 Training (BPTT)

-   Loss computed at each step 
-   Error flows backward 
-   Gradients computed for Wₓ, Wₕ, Wᵧ 
-   Same weights updated

---

## 🔁 Training More Sentences

"I love pizza"   
"You love AI" 

Repeat same steps 

---

## 🚀 Inference

Input: "I love"

-   compute h₁ 
-   compute h₂ 
-   compute y₂ 
-   softmax

Example:

AI → 0.6   
pizza → 0.4 

Prediction = AI 

---

## ✅ Final Flow

-   sentence → tokens 
-   tokens → embeddings 
-   initialize h₀ 
-   for each word:  
      - compute hₜ   
      - compute yₜ   
      - softmax   
      - compute loss 
-   backprop 
-   update weights

---

🧠 FINAL COMPLETE FLOW DURING TRAINING

Input → Embedding → Hidden State → Output → Softmax → Loss → Backprop → Update Wx, Wh, Wy (repeat for all sentences)

🧠 FINAL COMPLETE FLOW DURING TRAINING

Input → Embedding → Hidden State → Logits → Softmax → Prediction (repeat until end condition)

Clarity:

1.  Because the hidden state is overwritten at every step, RNNs struggle with long‑range dependencies.
    
2.  Gradients either vanish or explode during BPTT.
    
3.  This naturally leads to: • GRU → adds gates to control memory flow • LSTM → adds a separate cell state to preserve long‑term information
    
4.  h₁ = tanh(Wx·x₁ + Wh·hₜ₋₁ + b) • At every step, you overwrite/update the previous state • Information is: combined compressed partially lost