# =========================
# 0. Imports
# =========================
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict, Counter
import numpy as np
import random
import pandas as pd
from transformers import pipeline


device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# 1. Session construction
# =========================
def build_sessions(df):
    sessions = (
    df.sort_values(["AnonID", "SessionNo", "QueryIndex"])
      .groupby(["AnonID", "SessionNo"], sort=False)
      .apply(lambda x: x.to_dict("records"))
      .tolist()
    )   
    return sessions

def build_samples(sessions):
    samples = []
    for s in sessions:
        for i in range(1, len(s)):
            samples.append({
                "history": [x["Query"] for x in s[:i]],
                "target": s[i]["DocIndex"],
                "candidates": s[i]["CandiList"].split("\t")
            })
    return samples

# =========================
# 2. Vocabulary
# =========================
def build_vocab(samples, min_freq=2):
    c = Counter()
    for s in samples:
        for q in s["history"] + [s["target"]]:
            # be robust to non-string values (IDs, numbers, etc.)
            if isinstance(q, str):
                tokens = q.split()
            elif isinstance(q, (list, tuple)):
                tokens = [str(x) for x in q]
            else:
                tokens = str(q).split()
            c.update(tokens)
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, f in c.items():
        if f >= min_freq:
            vocab[w] = len(vocab)
    return vocab

def encode(q, vocab, max_len=10):
    # accept string or iterable; return fixed-length list of ids (pad=0)
    if isinstance(q, str):
        tokens = q.split()
    elif isinstance(q, (list, tuple)):
        tokens = [str(x) for x in q]
    else:
        tokens = str(q).split()
    ids = [vocab.get(w, 1) for w in tokens]
    ids = ids[:max_len]
    ids += [0] * max(0, max_len - len(ids))
    return ids

# =========================
# 3. Dataset
# =========================

MAX_SESSION_LEN = 10

class AOL4PSDataset(Dataset):
    def __init__(self, samples, vocab, max_q_len=10, max_sess_len=10):
        self.samples = samples
        self.vocab = vocab
        self.max_q_len = max_q_len
        self.max_sess_len = max_sess_len

    def pad_query(self, q):
        q = q[:self.max_q_len]
        return q + [0] * (self.max_q_len - len(q))

    def pad_session(self, sess):
        sess = sess[-self.max_sess_len:]
        pad = [[0] * self.max_q_len for _ in range(self.max_sess_len - len(sess))]
        return pad + sess

    def __getitem__(self, idx):
        s = self.samples[idx]

        hist = [encode(q, self.vocab, self.max_q_len) for q in s["history"]]
        hist = self.pad_session(hist)

        tgt = encode(s["target"], self.vocab, self.max_q_len)

        # queries/indices must be long for embedding lookup
        return torch.tensor(hist, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)

    def __len__(self):
        return len(self.samples)


# =========================
# 4. RNN Model
# =========================
class RNNQueryModel(nn.Module):
    def __init__(self, vocab_size, dim=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.q_rnn = nn.GRU(dim, dim, batch_first=True)
        self.s_rnn = nn.GRU(dim, dim, batch_first=True)

    def encode_query(self, q):
        emb = self.emb(q)
        _, h = self.q_rnn(emb)
        return h.squeeze(0)

    def forward(self, hist):
        B, T, L = hist.shape
        hist = hist.view(B*T, L)
        q_emb = self.encode_query(hist).view(B, T, -1)
        _, s = self.s_rnn(q_emb)
        return s.squeeze(0)

# =========================
# 5. Training & Loss
# =========================
def ranking_loss(pos, neg):
    return torch.mean(torch.relu(1 - pos + neg))

def train_epoch(model, loader, opt):
    model.train()
    total = 0
    for h, t in loader:
        h, t = h.to(device), t.to(device)
        s_emb = model(h)
        pos = (s_emb * model.encode_query(t)).sum(-1)

        neg_t = t[torch.randperm(t.size(0))]
        neg = (s_emb * model.encode_query(neg_t)).sum(-1)

        loss = ranking_loss(pos, neg)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    return total / len(loader)

# =========================
# 6. Evaluation
# =========================
def evaluate(model, samples, vocab, K=10):
    model.eval()
    recall, mrr, ndcg = [], [], []

    with torch.no_grad():
        for s in samples:  # limit for speed
            hist = torch.tensor(
                [encode(q, vocab) for q in s["history"]]
            ).unsqueeze(0).to(device)

            sess = model(hist)

            scores = []
            for c in s["candidates"]:
                q = torch.tensor(encode(c, vocab)).unsqueeze(0).to(device)
                scores.append((sess * model.encode_query(q)).sum())

            scores = torch.stack(scores)
            ranking = scores.argsort(descending=True)

            if s["target"] not in s["candidates"]:
                continue

            target_idx = s["candidates"].index(s["target"])
            rank = (ranking == target_idx).nonzero(as_tuple=True)[0].item() + 1

            recall.append(rank <= K)
            mrr.append(1 / rank)
            ndcg.append(1 / np.log2(rank + 1))

    return np.mean(recall), np.mean(mrr), np.mean(ndcg)

# =========================
# 7. EVALUATE WITH OTR METRIC
# =========================

model_id = "openai/gpt-oss-20b"

pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype="auto",
    device_map="auto",
)

def build_prompt(query, title, url):
    return (
        "Given the information below, determine whether the document is "
        "primarily about the query or strongly relevant to it.\n\n"
        f"Query:\n{query}\n\n"
        f"Document Title:\n{title}\n\n"
        f"URL:\n{url}\n\n"
        "Answer ONLY with YES or NO."
    )

def llm_relevance(pipe, query, title, url):
    """
    Returns:
        1 if the document is relevant to the query
        0 otherwise
    """

    # Build a neutral classification-style prompt
    prompt = (
        f"Query: {query}\n"
        f"Title: {title}\n"
        f"URL: {url}\n\n"
        "Relevant?"
    )

    # Tokenize input
    inputs = pipe.tokenizer(
        prompt,
        return_tensors="pt"
    ).to(pipe.device)

    # Forward pass (NO generation)
    with torch.no_grad():
        outputs = pipe.model(**inputs)
        logits = outputs.logits[:, -1, :]  # logits of next token

    # Token IDs for YES / NO
    yes_id = pipe.tokenizer.encode(" YES", add_special_tokens=False)[0]
    no_id  = pipe.tokenizer.encode(" NO",  add_special_tokens=False)[0]

    # Binary decision
    return int(logits[0, yes_id] > logits[0, no_id])


"""
def llm_relevance(pipe, query, title, url, max_new_tokens=5):
    prompt = build_prompt(query, title, url)

    messages = [{"role": "user", "content": prompt}]

    output = pipe(
        messages,
        max_new_tokens=max_new_tokens,
        temperature=0.6,
    )
    print(output[0]["generated_text"][-1]["content"].strip().upper())
    text = output[0]["generated_text"][-1]["content"].strip().upper()
    return 1 if "\"YES\"" in text else 0
"""
def compute_otr_at_k(pipe, query, ranked_candidates, K, doc):
    relevant = 0

    for c in ranked_candidates[:K]:
        relevant += llm_relevance(
            pipe,
            query=query,
            title=doc[doc["DocIndex"]==c]["Title"].iloc[0],
            url=doc[doc["DocIndex"]==c]["Url"].iloc[0],
        )

    return relevant / K


def evaluate_with_otr(model, samples, vocab, pipe, doc, K=10, max_eval=200):
    model.eval()

    recall, mrr, ndcg, otr = [], [], [], []

    with torch.no_grad():
        for s in samples[:max_eval]:  # limit for cost
            hist = torch.tensor(
                [encode(q, vocab) for q in s["history"]]
            ).unsqueeze(0).to(device)

            sess_emb = model(hist)

            scores = []
            for c in s["candidates"]:
                q = torch.tensor(encode(c, vocab)).unsqueeze(0).to(device)
                scores.append((sess_emb * model.encode_query(q)).sum().item())

            ranked_idx = np.argsort(scores)[::-1]
            ranked_candidates = [s["candidates"][i] for i in ranked_idx]

            # ===== Traditional metrics =====
            if s["target"] in s["candidates"]:
                rank = ranked_candidates.index(s["target"]) + 1
                recall.append(rank <= K)
                mrr.append(1 / rank)
                ndcg.append(1 / np.log2(rank + 1))

            # ===== OTR@K =====
            otr.append(
                compute_otr_at_k(
                    pipe,
                    query=s["history"],
                    ranked_candidates=ranked_candidates,
                    K=K,
                    doc=doc,
                )
            )


    return (
        np.mean(recall),
        np.mean(mrr),
        np.mean(ndcg),
        np.mean(otr),
    )


# =========================
# 8. RUN EVERYTHING
# =========================


if __name__ == "__main__":
    df = pd.read_csv("/home/gajdomat/ni-mvi/semestral/data_final.csv")
    df_docs = pd.read_csv("/home/gajdomat/ni-mvi/semestral/doc.csv", sep='\t')
    sessions = build_sessions(df)
    # print("Session: ", sessions)
    samples = build_samples(sessions)
    # print("Samples: ", samples)

    random.shuffle(samples)
    split = int(0.8 * len(samples))
    train_samples = samples[:split]
    test_samples = samples[split:]

    # print("Train Samples: ", train_samples)
    # print("Test Samples: ", test_samples)

    vocab = build_vocab(train_samples)

    # print("Vocab: ", vocab)

    train_ds = AOL4PSDataset(train_samples, vocab)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    # print("Train dataset: ", train_ds)
    # print("Train loader: ", train_loader)
    h, t = next(iter(train_loader))
    # print(h.shape, t.shape)

    model = RNNQueryModel(len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    K=5
    best_recall = -1.0
    best_epoch = -1
    best_state = None

    for epoch in range(50):
        loss = train_epoch(model, train_loader, optimizer)
        r, m, n, o = evaluate_with_otr( model, test_samples, vocab, pipe=pipe, doc=df_docs, K=K, ) 
        print( f"Epoch {epoch}: loss={loss:4f} | Recall@{K}={r:.3f} | MRR@{K}={m:.3f} | nDCG@{K}={n:.3f} | OTR@{K}={o:.3f}" ) 
        # ===== Track best model =====
        if r > best_recall:
            best_recall = r
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
    print(f"\nBest model found at epoch {best_epoch} (Recall@{K}={best_recall:.3f})")
    model.load_state_dict(best_state)
    model.to(device)
    r, m, n, o = evaluate_with_otr(
        model,
        test_samples,
        vocab,
        pipe=pipe,
        doc=df_docs,
        K=K,
    )

    print("\n===== FINAL TEST RESULTS (BEST MODEL) =====")
    print(
        f"Recall@{K}={r:.3f} | "
        f"MRR@{K}={m:.3f} | "
        f"nDCG@{K}={n:.3f} | "
        f"OTR@{K}={o:.3f}"
    )

