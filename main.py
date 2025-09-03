import torch
import torch.nn as nn
import tiktoken as tiktoken
import torchinfo
import collections
from torch.nn import ModuleList
def train(net, vocab_size=None, num_epochs=None, corpus=None):
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(num_epochs):
        for batch in corpus:
            x, y = batch
            optimizer.zero_grad()
            logits = net(x)
            loss = loss_fn(logits.view(-1, vocab_size), y.view(-1))
            loss.backward()
            optimizer.step()
class SimpleBytePairEncoding:
    def __init__(self):
        super().__init__()
        self.vocab = {}
        self.lookup_table = {}
        self.last_id = 255
        for i in range(256):
            token = bytes([i])
            self.vocab[i] = token.decode(errors="ignore")
            self.lookup_table[self.vocab[i]] = i
    def tokenize(self, x: str):
        x_bits = list(x.encode("utf-8"))
        ids = x_bits[:]
        return x_bits, ids
    def format_n_grams(self, x_bits, n_grams: int):
        n_grams_list = []
        n = 0
        while n < len(x_bits) - n_grams:
            n_gram = tuple(x_bits[n: n + n_grams])
            n_grams_list.append(n_gram)
            n += 1
        return n_grams_list
    def replace(self, sequence, x, identifier):
        new_seq = []
        i = 0
        while i < len(sequence):
            if i < len(sequence) - 1 and (sequence[i], sequence[i + 1]) == x:
                new_seq.append(identifier)
                i += 2
            else:
                new_seq.append(sequence[i])
                i += 1
        return new_seq
    def record(self, token: bytes):
        self.last_id += 1
        self.lookup_table[token] = self.last_id
        self.vocab[self.last_id] = token.decode(errors="ignore")
        return self.last_id
    def count(self, x_bits):
        pairs = list(zip(x_bits, x_bits[1:]))
        counter = collections.Counter(pairs)
        if not counter:
            return None
        (most_common_pair, count) = counter.most_common(1)[0]
        return counter, most_common_pair
    def decode(self, ids) -> str:
        chars = []
        for i in ids:
            if i in self.vocab:
                chars.append(self.vocab[i])
            else:
                chars.append(chr(i))
        return "".join(chars)
    def unique(self, x):
        return len(set(x))
    def train(self, texts, vocab_size=1000):
        corpus = [list(text.encode("utf-8")) for text in texts]
        while self.last_id < vocab_size - 1:
            stats = collections.Counter()
            for word in corpus:
                stats.update(zip(word, word[1:]))
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            token = bytes([best_pair[0]]) + bytes([best_pair[1]])
            new_id = self.record(token)
            corpus = [self.replace(word, best_pair, new_id) for word in corpus]
    def encode(self, text: str):
        ids = list(text.encode("utf-8"))
        for token, idx in self.lookup_table.items():
            if isinstance(token, bytes) and len(token) == 2:
                pair = (token[0], token[1])
                ids = self.replace(ids, pair, idx)
        return ids
class Tokenizer_ContionousBagOfWords(nn.Module):
    def __init__(self, vocab_size, embedding_size, max_embed_norm=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, max_norm=max_embed_norm)
        self.unembedding_layer = nn.Linear(embedding_size, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x = torch.mean(x, dim=1)
        x = self.unembedding_layer(x)
        return x
class Tokenizer_SkipGram(nn.Module):
    def __init__(self, vocab_size, embedding_size, max_embed_norm=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, max_norm=max_embed_norm)
        self.unembedding_layer = nn.Linear(embedding_size, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x = self.unembedding_layer(x)
        return x
class Network(nn.Module):
    def __init__(self, vocab_size, embedding_size, key_cache=None, value_cache=None,
                 num_heads=16, num_channels=64, rope_factor=1000, max_seq_len=3256, latent_factor=16, num_buckets=12):
        super().__init__()
        self.layers = 0
        self.num_buckets = num_buckets
        self.prediction_layer = nn.Linear(num_heads, vocab_size)
        self.latent_embed = nn.Linear(embedding_size, embedding_size // latent_factor)
        self.embed_latent = nn.Linear(embedding_size // latent_factor, embedding_size)
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.num_heads = num_heads
        self.num_channels = num_channels
        self.rope_factor = rope_factor
        self.max_seq_len = max_seq_len
        self.key_cache = key_cache
        self.value_cache = value_cache
        self.lambd1 = nn.Parameter(torch.tensor(0.12))
        self.lambd2 = nn.Parameter(torch.tensor(0.24))
        self.lambd3 = nn.Parameter(torch.tensor(0.82))
        self.lambd4 = nn.Parameter(torch.tensor(0.55))
        self.lambd_init = 0.272
        self.W_q = nn.Parameter(torch.empty(embedding_size, embedding_size))
        self.W_k = nn.Parameter(torch.empty(embedding_size, embedding_size))
        self.W_v = nn.Parameter(torch.empty(embedding_size, embedding_size))
        self.W_o = nn.Parameter(torch.empty(embedding_size, embedding_size))
        nn.init.xavier_uniform_(self.W_q)
        nn.init.xavier_uniform_(self.W_k)
        nn.init.xavier_uniform_(self.W_v)
        nn.init.xavier_uniform_(self.W_o)
        self.linear_layer = nn.Linear(embedding_size, vocab_size)
        self.tokenizerCBOW = Tokenizer_ContionousBagOfWords(vocab_size, embedding_size)
        self.tokenizerSkipGram = Tokenizer_SkipGram(vocab_size, embedding_size)
    def update_kv_cache(self, k, v, q, max_kv_cache, min_kv_cache):
        candidate_keys = torch.cat([self.key_cache, k], dim=1)
        candidate_values = self.latent_embed(torch.cat([self.value_cache, v], dim=1))
        candidate_keys = self.latent_embed(candidate_keys)
        candidate_values = self.latent_embed(candidate_values)
        sims = torch.F.cosine_similarity(candidate_keys, q.unsqueeze(1), dim=-1)
        _, best_indices = torch.topk(sims, k=min_kv_cache, dim=-1)
        batch_idx = torch.arange(best_indices.size())
        self.key_cache = candidate_keys[batch_idx, best_indices]
        self.value_cache = candidate_values[batch_idx, best_indices]
        self.key_cache = self.key_cache[..., -max_kv_cache:]
        self.value_cache = self.value_cache[..., -max_kv_cache:]
    def attention(self, x, w_q, w_k, w_v):
        max_kv_cache: int = 2048
        min_kv_cache: int = 1024
        mask = torch.stack([torch.tril(torch.ones(x.size(1), x.size(1))), torch.tril(torch.ones(x.size(1), x.size(1)))])
        mask = mask.repeat(x.size(0) // 2, 1, 1)
        q = torch.matmul(x, w_q)
        k = torch.matmul(x, w_k)
        v = torch.matmul(x, w_v)
        self.update_kv_cache(k, v, q, max_kv_cache, min_kv_cache)
        self.key_cache = self.embed_latent(self.key_cache)
        self.value_cache = self.embed_latent(self.value_cache)
        bucketed_query = self.lsh_buckets(self.num_buckets, q)
        b_seq_idx = torch.argsort(bucketed_query)
        unique_groups = torch.unique(bucketed_query)
        qx = q[b_seq_idx]
        kx = self.key_cache[b_seq_idx]
        vx = self.value_cache[b_seq_idx]
        out = torch.zeros_like(qx)
        out_final = torch.zeros_like(out)
        for _ in unique_groups:
            idx = (bucketed_query == _).nonzero(as_tuple=True)[0]
            q_b, k_b, v_b = qx[idx], kx[idx], vx[idx]
            q1, q2 = q_b[..., : q_b.size(-1) // 2], q_b[..., q_b.size(-1) // 2:]
            k1, k2 = k_b[..., : k_b.size(-1) // 2], k_b[..., k_b.size(-1) // 2:]
            d = q1.size(-1)
            s = 1 / torch.sqrt(torch.tensor(d, dtype=torch.float32))
            a1 = torch.matmul(q1, k1.transpose(-1, -2)) * s
            a2 = torch.matmul(q2, k2.transpose(-1, -2)) * s
            out[idx] = torch.matmul(
                torch.softmax(a1, dim=-1) - self.lambd_init * torch.softmax(a2, dim=-1),
                v_b,
            )
            out_final[b_seq_idx] = out
        return out_final.masked_fill_(mask == 0, 1e-84)
    def lsh_buckets(self, n_embeds, tensor):
        batch_size, embedding_dim = tensor.shape
        projection = torch.randn(n_embeds, embedding_dim, device=tensor.device)
        bit_tensor = torch.matmul(projection, tensor.T)
        bit_tensor = (bit_tensor > 0).int()
        powers = 2 ** torch.arange(n_embeds - 1, -1, -1, device=tensor.device)
        bit_tensor = (bit_tensor * powers[:, None]).sum(dim=0)
        return bit_tensor % n_embeds
    def multi_head_attention(self, x):
        heads = [self.attention(x, self.W_q, self.W_k, self.W_v) for _ in range(self.num_heads)]
        O = torch.stack(heads)  
        num_heads, batch_size, seq_len, head_dim = O.shape
        O = O.permute(1, 0, 3, 2).reshape(batch_size, num_heads * head_dim, seq_len)
        group_norm = nn.GroupNorm(self.num_heads, num_heads * head_dim)
        O = group_norm(O)
        O = O.reshape(batch_size, num_heads, head_dim, seq_len).permute(1, 0, 3, 2)
        O = O * (1 - self.lambd_init)
        O = O.permute(1, 2, 0, 3).reshape(batch_size, seq_len, num_heads * head_dim)
        return torch.matmul(O, self.W_o)
    def rotary_position_embeddings(self, x):
        dim_size = x.size(-1)
        theta = 1.0 / (self.rope_factor ** torch.arange(0, dim_size, 2).float() / dim_size)
        seq_indices = torch.arange(self.max_seq_len, dim_size // 2, -1)
        position_embedding = torch.outer(seq_indices.float(), theta).float()
        return torch.cat([x[..., :dim_size // 2] * position_embedding.sin(),
                          x[..., dim_size // 2:] * position_embedding.cos()], dim=-1)
    def forward(self, x, layers: int):
        x = self.tokenizerSkipGram(x)
        x = self.rotary_position_embeddings(x)
        x = self.multi_head_attention(x)
        x = self.prediction_layer(x)
        self.lambd = torch.exp(self.lambd1 * self.lambd2) - torch.exp(self.lambd3 * self.lambd4) + self.lambd_init
        return x
def count_parameters(model):
    sum_a = 0
    for x in model.parameters():
        if x.requires_grad:
            sum_a += x.numel()
    return sum_a
vocab_size = 5000
embedding_size = 512
rope_factor = 1000
max_seq_len = 3285
latent_factor = 16
num_buckets = 512
num_stacks = 32
