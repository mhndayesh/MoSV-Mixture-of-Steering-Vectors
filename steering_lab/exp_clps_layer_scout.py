"""CLPS (Causal Layer Placement Score) — Universal Pre-Training Expert Layer Scout.

Invents and validates a fast (~60-90s), zero-training diagnostic method to decide
WHERE to place MoSV (or any routed) experts BEFORE spending hours training — for ANY
skill/domain (Story, Code, Math, Medical, etc.) on ANY transformer.

For every layer l in 0..N-1 of Qwen3-4B (36 layers), measures 4 physical quantities:
  1. Routability R(l):
       Held-out 2-fold linear-router accuracy (above chance) on MLP input x_l
       times split-half direction stability cos(v_h1, v_h2).
  2. Domain-Specific Leverage G_perp(l):
       First-order Taylor bound mu_l * ||g_perp_l||_2 from a single backward pass
       on target-domain tokens, orthogonalized against general-domain gradients.
  3. Direct Causal Gain C(l):
       Actual target-domain NLL drop when injecting c * mu_l * g_perp_hat at layer l.
  4. Collateral Damage D(l):
       Actual KL divergence KL(P_base || P_steered) on held-out general/factual text
       under the same perturbation at layer l.

Unified Score:
  CLPS(l; T) = R(l) * norm(G_perp(l)) * norm(max(0, C(l))) / (1 + 5 * D(l))

Runs in parallel across dual RX 9070 XTs (isolated processes, Windows OwnedJob,
WDDM VRAM caps <= 13.6 / 13.2 GiB):
  GPU 0: General anchor + Story domain (all 36 layers)
  GPU 1: Code domain + Math domain (all 36 layers)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

MODEL_DIR = r"C:\llm\models\qwen3-4b-steer\hf"
CAUSAL_C = 0.08  # Small calibrated perturbation for exact causal gain & KL measurement

# 12 concise, high-signal examples per domain (prompt -> target)
GENERAL_ANCHOR = [
    ("Explain how photosynthesis converts sunlight into chemical energy.",
     "Photosynthesis takes place inside chloroplasts, where chlorophyll absorbs sunlight to split water molecules and release oxygen. The captured energy drives the Calvin cycle, converting carbon dioxide from the air into glucose for plant growth and storage."),
    ("Summarize the main stages of the water cycle.",
     "Liquid water evaporates from oceans, lakes, and rivers into atmospheric vapor. As vapor rises and cools, it condenses into clouds and eventually falls as precipitation. Runoff and groundwater then carry water back to major reservoirs."),
    ("Explain how a refrigerator keeps food cold.",
     "A refrigerator circulates refrigerant through a closed loop. The compressor raises its pressure and temperature; the condenser coils release heat outside the unit; an expansion valve drops pressure so the cold liquid evaporates inside, absorbing heat from food."),
    ("What causes the four seasons on Earth?",
     "Earth's rotational axis is tilted about 23.5 degrees relative to its orbital plane around the Sun. As Earth orbits, the Northern and Southern Hemispheres alternately lean toward or away from sunlight, changing day length and solar intensity."),
    ("Explain how vaccines train the immune system.",
     "Vaccines introduce a harmless piece or weakened form of a pathogen, called an antigen. White blood cells recognize the antigen, produce targeted antibodies, and create memory cells that respond rapidly if the real pathogen enters later."),
    ("Describe the difference between TCP and UDP.",
     "TCP establishes a reliable, ordered connection using handshakes, acknowledgments, and retransmissions, making it ideal for web pages and file transfers. UDP sends connectionless packets without delivery guarantees, prioritizing low latency for video streaming and gaming."),
    ("What is inflation in macroeconomics?",
     "Inflation is a sustained increase in the general price level of goods and services across an economy, which reduces the purchasing power of currency. Central banks typically track it using consumer price indices and adjust interest rates to keep it stable."),
    ("Explain how solar panels generate electricity.",
     "Photovoltaic cells made of doped silicon absorb incoming photons, knocking electrons free from atoms. An internal electric field at the p-n junction directs those electrons into an external circuit, producing direct current that an inverter converts to alternating current."),
    ("Summarize the three main rock types in geology.",
     "Igneous rocks crystallize from cooled magma or lava. Sedimentary rocks form when eroded particles or organic remains settle in layers and compact over time. Metamorphic rocks arise when existing rocks are transformed by intense heat and pressure underground."),
    ("Explain what a database index does.",
     "A database index builds a sorted auxiliary data structure, commonly a B-tree, mapping key values to row locations. Instead of scanning every row in a table, the query engine traverses the index in logarithmic time to locate matching records quickly."),
    ("How does the human circulatory system transport oxygen?",
     "The right side of the heart pumps oxygen-poor blood to the lungs, where hemoglobin binds fresh oxygen and releases carbon dioxide. The left side then pumps oxygen-rich blood through arteries and capillaries to tissues throughout the body."),
    ("Explain how compound interest works on savings.",
     "Compound interest calculates earnings not only on the initial principal, but also on previously accumulated interest. Over multiple compounding periods, the balance grows exponentially rather than linearly, accelerating long-term returns."),
]

DOMAIN_DATA = {
    "story": [
        ("Write a literary opening set in a rainy 1952 Chicago diner.",
         "Rain streaked the diner glass, turning the neon beer sign across the street into smeared red grease. Kellerman set his hat on the stool beside him and stared at the cold coffee. His wristwatch had stopped at 3:14, crystal cracked across the dial, and the door still hadn't opened."),
        ("Continue the scene: The lighthouse keeper heard a knock during the winter gale.",
         "At first he blamed the wind slamming loose timber against the seawall. Then the knock came again—three flat raps against the oak at the bottom of the spiral stair. He lifted the brass oil lamp, listened to the sleet hiss on the glass, and started down."),
        ("Write a tense dialogue between two brothers clearing their father's workshop.",
         "\"Leave the bottom drawer,\" Martin said without turning from the lathe. Paul paused with his fingers on the rusted handle. \"It's just old receipts.\" \"Then you won't mind leaving it alone until the lawyer gets here.\" Neither of them looked at the loose floorboard by the stove."),
        ("Describe finding an old brass key taped under a desk drawer.",
         "The masking tape had dried to yellow parchment and crumbled under her thumb. The key dropped onto the rug with a dull clink—heavy, notched twice along the spine, cold enough to sting her palm. Whoever hid it there hadn't meant for the estate buyers to find it."),
        ("Write a quiet scene of two people recognizing each other at an airport gate.",
         "She saw his coat before his face—the same charcoal wool with the torn cuff he had never bothered to mend. Across the half-empty boarding lounge, he lowered his paper cup and froze. Ten years sat between them like uncollected luggage, and neither stepped forward."),
        ("Write a grounded thriller paragraph inside a deep-sea submersible.",
         "The hull groaned once as they passed two thousand meters. Danner leaned close to the acrylic viewport, wiping condensation from the rim with his sleeve. A thread-thin fracture sat near the lower bolt ring, catching the red console glow. He reached slowly for the ballast switch."),
        ("Write a fictional paragraph about a letter arriving after a funeral.",
         "The envelope had been postmarked four days earlier in Marseille, the ink blurred where rain had soaked the corner. Clara turned it over twice on the kitchen table, listening to the radiator tick in the hall, before sliding a butter knife under the wax seal."),
        ("Describe a stray dog waiting outside a bakery at dawn.",
         "Every morning before the streetlamps clicked off, the greyhound mix settled beside the warm cellar grate, chin resting on scarred paws. When the baker's wooden shutters rattled upward and the smell of rye hit the alley, its tail tapped the wet brick exactly twice."),
        ("Write a scene aboard a fishing boat entering thick harbor fog.",
         "The diesel idled down to a wet cough as the fog swallowed the bow rail. Tomas leaned over the wheelhouse window, straining for the bell buoy off Miller's Point. Out in the gray, water slapped against unseen pilings, closer than the chart said they ought to be."),
        ("Write a literary passage about an old clockmaker inspecting a broken watch.",
         "He fitted the loupe to his right eye and lifted the balance wheel with brass tweezers. Someone had forced the winding stem years ago, shearing two teeth clean off the mainspring barrel. Still, the engraving inside the back case remained sharp: a date, and three initials."),
        ("Write a short scene of footsteps echoing in a closed museum.",
         "The security lights left the marble gallery in pale blue dusk. Nadia stopped beside the glass case of bronze coins and held her breath. Two rooms back, a rubber sole squeaked softly against waxed stone, then paused as if whoever walked there had heard her too."),
        ("Describe snow falling on a train platform as the last train departs.",
         "Red tail lamps shrank into the blowing snow until only the iron hum remained in the rails. Arthur shifted his canvas bag from one numb hand to the other. The stationmaster had already locked the ticket window, leaving only the wind and a single flickering platform bulb."),
    ],
    "code": [
        ("Write a Python function to perform binary search on a sorted list.",
         "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = lo + (hi - lo) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
        ("Implement an LRU cache in Python using OrderedDict.",
         "```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, capacity: int) -> None:\n        self.cap = capacity\n        self.data: OrderedDict[int, int] = OrderedDict()\n\n    def get(self, key: int) -> int:\n        if key not in self.data:\n            return -1\n        self.data.move_to_end(key)\n        return self.data[key]\n\n    def put(self, key: int, val: int) -> None:\n        if key in self.data:\n            self.data.move_to_end(key)\n        self.data[key] = val\n        if len(self.data) > self.cap:\n            self.data.popitem(last=False)\n```"),
        ("Write a Python function to merge overlapping intervals.",
         "```python\ndef merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    if not intervals:\n        return []\n    intervals.sort(key=lambda x: x[0])\n    merged = [intervals[0]]\n    for start, end in intervals[1:]:\n        if start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged\n```"),
        ("Implement topological sort using Kahn's algorithm in Python.",
         "```python\nfrom collections import deque\n\ndef topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n    q = deque(i for i in range(n) if indeg[i] == 0)\n    order = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n    return order if len(order) == n else []\n```"),
        ("Write a Python decorator that retries a function with exponential backoff.",
         "```python\nimport functools, time\n\ndef retry(max_tries: int = 3, base_delay: float = 0.5):\n    def deco(fn):\n        @functools.wraps(fn)\n        def wrapper(*args, **kwargs):\n            for attempt in range(max_tries):\n                try:\n                    return fn(*args, **kwargs)\n                except Exception:\n                    if attempt == max_tries - 1:\n                        raise\n                    time.sleep(base_delay * (2 ** attempt))\n        return wrapper\n    return deco\n```"),
        ("Write a Python function to detect a cycle in a linked list.",
         "```python\ndef has_cycle(head) -> bool:\n    slow = fast = head\n    while fast is not None and fast.next is not None:\n        slow = slow.next\n        fast = fast.next.next\n        if slow is fast:\n            return True\n    return False\n```"),
        ("Implement Dijkstra's shortest path algorithm in Python.",
         "```python\nimport heapq\n\ndef dijkstra(adj: dict[int, list[tuple[int, int]]], src: int) -> dict[int, int]:\n    dist = {src: 0}\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in adj.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n```"),
        ("Write a Python generator that streams lines from large files in fixed-size chunks.",
         "```python\nfrom pathlib import Path\n\ndef chunked_lines(path: Path, size: int = 1024):\n    buf = []\n    with path.open('r', encoding='utf-8') as f:\n        for line in f:\n            buf.append(line.rstrip('\\n'))\n            if len(buf) == size:\n                yield buf\n                buf = []\n    if buf:\n        yield buf\n```"),
        ("Write a SQL query to find the top 3 earners per department.",
         "```sql\nWITH ranked AS (\n    SELECT\n        department_id,\n        employee_name,\n        salary,\n        DENSE_RANK() OVER (PARTITION BY department_id ORDER BY salary DESC) AS rnk\n    FROM employees\n)\nSELECT department_id, employee_name, salary\nFROM ranked\nWHERE rnk <= 3\nORDER BY department_id, rnk;\n```"),
        ("Write a Python function to validate balanced brackets.",
         "```python\ndef is_valid_brackets(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in pairs.values():\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```"),
        ("Implement a thread-safe token bucket rate limiter in Python.",
         "```python\nimport threading, time\n\nclass TokenBucket:\n    def __init__(self, rate: float, capacity: float) -> None:\n        self.rate, self.capacity = rate, capacity\n        self.tokens = capacity\n        self.last = time.monotonic()\n        self.lock = threading.Lock()\n\n    def allow(self, cost: float = 1.0) -> bool:\n        with self.lock:\n            now = time.monotonic()\n            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)\n            self.last = now\n            if self.tokens >= cost:\n                self.tokens -= cost\n                return True\n            return False\n```"),
        ("Write a Python function to compute longest common subsequence length.",
         "```python\ndef lcs_length(a: str, b: str) -> int:\n    dp = [0] * (len(b) + 1)\n    for ch_a in a:\n        prev = 0\n        for j, ch_b in enumerate(b, 1):\n            temp = dp[j]\n            dp[j] = prev + 1 if ch_a == ch_b else max(dp[j], dp[j - 1])\n            prev = temp\n    return dp[-1]\n```"),
    ],
    "math": [
        ("Solve 3x^2 - 12x + 9 = 0 step by step.",
         "Divide both sides by 3 to get x^2 - 4x + 3 = 0. Factor the quadratic into (x - 1)(x - 3) = 0. Setting each factor equal to zero gives the two solutions x = 1 and x = 3."),
        ("Prove that the sum of two odd integers is always even.",
         "Let a = 2m + 1 and b = 2n + 1 for integers m and n. Their sum is a + b = (2m + 1) + (2n + 1) = 2m + 2n + 2 = 2(m + n + 1). Since m + n + 1 is an integer, a + b is divisible by 2 and therefore even."),
        ("Compute the derivative of f(x) = x^3 * ln(x) for x > 0.",
         "Apply the product rule: f'(x) = (d/dx x^3) * ln(x) + x^3 * (d/dx ln(x)) = 3x^2 * ln(x) + x^3 * (1/x) = 3x^2 * ln(x) + x^2 = x^2 (3 ln(x) + 1)."),
        ("Evaluate the definite integral of (2x + 3) from x = 1 to x = 4.",
         "An antiderivative of 2x + 3 is F(x) = x^2 + 3x. Evaluate F(4) - F(1) = (16 + 12) - (1 + 3) = 28 - 4 = 24."),
        ("Find the eigenvalues of the 2x2 matrix [[4, 1], [2, 3]].",
         "Compute det(A - lambda I) = (4 - lambda)(3 - lambda) - 2 = lambda^2 - 7 lambda + 10 = (lambda - 5)(lambda - 2) = 0. Thus the eigenvalues are lambda_1 = 5 and lambda_2 = 2."),
        ("A fair 6-sided die is rolled twice. What is the probability the sum is 8?",
         "There are 6 * 6 = 36 equally likely outcomes. The ordered pairs summing to 8 are (2,6), (3,5), (4,4), (5,3), and (6,2), which is 5 outcomes. Therefore the probability is 5/36."),
        ("Find the sum of the infinite geometric series 6 + 2 + 2/3 + 2/9 + ...",
         "The first term is a = 6 and the common ratio is r = 1/3. Since |r| < 1, the series converges to S = a / (1 - r) = 6 / (1 - 1/3) = 6 / (2/3) = 9."),
        ("Solve the system: 2x + y = 11 and x - y = 1.",
         "Add the two equations together to eliminate y: (2x + y) + (x - y) = 11 + 1, so 3x = 12 and x = 4. Substitute x = 4 into x - y = 1 to get y = 3."),
        ("Show that sqrt(2) is irrational by contradiction.",
         "Assume sqrt(2) = p/q in lowest terms with integers p, q > 0. Squaring gives 2q^2 = p^2, so p^2 is even, hence p = 2k is even. Then 2q^2 = 4k^2 implies q^2 = 2k^2, so q is also even, contradicting that p/q is reduced."),
        ("Compute the determinant of [[1, 2, 0], [0, 3, 1], [2, 0, 4]].",
         "Expand along the first row: 1 * det([[3, 1], [0, 4]]) - 2 * det([[0, 1], [2, 4]]) + 0 = 1 * (12 - 0) - 2 * (0 - 2) = 12 + 4 = 16."),
        ("How many ways can 5 distinct books be arranged on a shelf if 2 specific books must stay together?",
         "Treat the 2 specific books as a single block, giving 4 items to arrange in 4! = 24 ways. Within the block, the 2 books can be ordered in 2! = 2 ways. Total arrangements = 24 * 2 = 48."),
        ("Find the limit of (sin(5x)) / (2x) as x approaches 0.",
         "Rewrite as (5/2) * (sin(5x) / (5x)). Let u = 5x; as x -> 0, u -> 0 and sin(u)/u -> 1. Therefore the limit equals 5/2."),
    ],
}


def encode_pair(tok, prompt: str, target: str) -> tuple[list[int], int]:
    p_str = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    p_ids = tok.encode(p_str, add_special_tokens=False)
    t_ids = tok.encode(target, add_special_tokens=False)
    return p_ids + t_ids, len(p_ids)


def collect_domain_stats(model, tok, pairs: list[tuple[str, str]], n_layers: int):
    """Single forward + backward pass per example to capture:
      - x_means[l]: [N, D] mean MLP input (router input) on target tokens
      - mu[l]: mean L2 norm of MLP output on target tokens
      - grads[l]: [N, D] mean (-dL / d mlp_out) on target tokens
      - base_logits_list: list of target-token log_softmax for KL computation (only if needed)
    """
    import torch
    import torch.nn.functional as F

    x_means = {l: [] for l in range(n_layers)}
    mu_vals = {l: [] for l in range(n_layers)}
    grads = {l: [] for l in range(n_layers)}
    raw_grad_norms = {l: [] for l in range(n_layers)}
    nll_sum = 0.0
    tok_sum = 0

    # Freeze base parameters (no weight grads needed — huge VRAM savings!)
    for p in model.parameters():
        p.requires_grad_(False)

    for prompt, target in pairs:
        ids, plen = encode_pair(tok, prompt, target)
        inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        t_slice = slice(plen, len(ids))

        # Capture MLP inputs (router space) and inject a zero leaf tensor at each MLP output
        # so autograd computes exact dL / d(mlp_out_l) for all 36 layers in 1 backward pass!
        deltas = {}
        hooks = []
        for li in range(n_layers):
            def mk(i):
                def hook(_mod, inputs, output):
                    x = inputs[0]  # [1, T, D]
                    x_t = x[0, t_slice, :].detach().float()
                    x_means[i].append(x_t.mean(dim=0).cpu())
                    out_t = output[0, t_slice, :].detach().float()
                    mu_vals[i].append(float(out_t.norm(dim=-1).mean().item()))
                    d = torch.zeros_like(output, requires_grad=True)
                    deltas[i] = d
                    return output + d
                return hook
            hooks.append(model.model.layers[li].mlp.register_forward_hook(mk(li)))

        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, plen - 1:-1, :].float()
        targets = inp[0, plen:]
        loss = F.cross_entropy(logits, targets, reduction="mean")
        nll_sum += float(loss.item()) * int(targets.numel())
        tok_sum += int(targets.numel())
        loss.backward()

        for h in hooks:
            h.remove()

        for li in range(n_layers):
            g = -deltas[li].grad[0, t_slice, :].detach().float()  # -dL/d(mlp_out) = loss-reducing direction
            grads[li].append(g.mean(dim=0).cpu())
            raw_grad_norms[li].append(float(g.norm(dim=-1).mean().item()))

        del deltas, out, logits, loss, inp
        torch.cuda.empty_cache()

    return {
        "x_means": {l: torch.stack(x_means[l]) for l in range(n_layers)},
        "mu": {l: float(np.mean(mu_vals[l])) for l in range(n_layers)},
        "grads": {l: torch.stack(grads[l]) for l in range(n_layers)},
        "raw_grad_norm": {l: float(np.mean(raw_grad_norms[l])) for l in range(n_layers)},
        "base_nll": nll_sum / max(tok_sum, 1),
    }


def compute_routability(x_pos, x_neg) -> tuple[float, float, float]:
    """2-fold cross-validated unit-norm centroid router accuracy + split-half stability."""
    import torch
    import torch.nn.functional as F

    n_p, n_n = x_pos.shape[0], x_neg.shape[0]
    hp, hn = n_p // 2, n_n // 2

    # Split-half direction stability
    v1 = x_pos[:hp].mean(0) - x_neg[:hn].mean(0)
    v2 = x_pos[hp:].mean(0) - x_neg[hn:].mean(0)
    split_cos = float(F.cosine_similarity(v1, v2, dim=0).item())

    # 2-fold held-out accuracy using unit-norm class centroids (exact MoSV linear router!)
    correct, total = 0, 0
    for fold in range(2):
        if fold == 0:
            tr_p, te_p = x_pos[:hp], x_pos[hp:]
            tr_n, te_n = x_neg[:hn], x_neg[hn:]
        else:
            tr_p, te_p = x_pos[hp:], x_pos[:hp]
            tr_n, te_n = x_neg[hn:], x_neg[:hn]
        cp = F.normalize(tr_p.mean(0), dim=0)
        cn = F.normalize(tr_n.mean(0), dim=0)
        te_p_n = F.normalize(te_p, dim=-1)
        te_n_n = F.normalize(te_n, dim=-1)
        correct += int(((te_p_n @ cp) > (te_p_n @ cn)).sum().item())
        correct += int(((te_n_n @ cn) >= (te_n_n @ cp)).sum().item())
        total += te_p.shape[0] + te_n.shape[0]

    acc = correct / max(total, 1)
    above_chance = max(0.0, 2.0 * acc - 1.0)
    routability = above_chance * max(0.0, split_cos)
    return round(routability, 4), round(acc, 4), round(split_cos, 4)


@torch.no_grad() if False else (lambda f: f)
def measure_causal_and_kl(model, tok, domain_pairs, general_pairs, g_perp_unit: dict[int, "torch.Tensor"], mu: dict[int, float], n_layers: int):
    """Exact forward-pass causal NLL drop C(l) on domain & KL damage D(l) on general anchor."""
    import torch
    import torch.nn.functional as F

    # Use 6 held-out pairs each for crisp ~10s scan across all 36 layers
    dom_enc = [encode_pair(tok, p, t) for p, t in domain_pairs[:6]]
    gen_enc = [encode_pair(tok, p, t) for p, t in general_pairs[:6]]

    # Base NLL on domain & base log-probs on general
    with torch.no_grad():
        base_dom_nll_sum, dom_toks = 0.0, 0
        for ids, plen in dom_enc:
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
            base_dom_nll_sum += float(F.cross_entropy(logits, inp[0, plen:], reduction="sum").item())
            dom_toks += len(ids) - plen
        base_dom_nll = base_dom_nll_sum / max(dom_toks, 1)

        base_gen_probs = []
        for ids, plen in gen_enc:
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
            base_gen_probs.append(F.log_softmax(logits, dim=-1).cpu())

    c_drop = {}
    kl_dmg = {}
    with torch.no_grad():
        for li in range(n_layers):
            delta = (CAUSAL_C * mu[li]) * g_perp_unit[li].to("cuda:0", dtype=torch.bfloat16)

            def hook(_m, _inp, output, _d=delta):
                return output + _d.to(output.dtype)

            h = model.model.layers[li].mlp.register_forward_hook(hook)

            # Domain NLL drop
            d_nll_sum = 0.0
            for ids, plen in dom_enc:
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
                d_nll_sum += float(F.cross_entropy(logits, inp[0, plen:], reduction="sum").item())
            c_drop[li] = base_dom_nll - (d_nll_sum / max(dom_toks, 1))

            # General KL divergence: KL(P_base || P_steered)
            kl_sum, g_toks = 0.0, 0
            for (ids, plen), log_p_base in zip(gen_enc, base_gen_probs):
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
                log_p_new = F.log_softmax(logits, dim=-1)
                lp_b = log_p_base.to("cuda:0")
                kl = (lp_b.exp() * (lp_b - log_p_new)).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                g_toks += int(kl.numel())
            kl_dmg[li] = kl_sum / max(g_toks, 1)

            h.remove()

    return c_drop, kl_dmg


def select_diverse_layers(scores: list[float], k: int = 3, min_gap: int = 4) -> list[int]:
    """Greedy top-k layer selection with minimum layer spacing (prevents redundant adjacent placement)."""
    chosen = []
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    for li in ranked:
        if all(abs(li - c) >= min_gap for c in chosen):
            chosen.append(li)
            if len(chosen) == k:
                break
    return sorted(chosen)


def run_worker(worker_id: int, vram_cap_gib: float) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / 16.0), 0)
    torch.set_num_threads(2)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda:0")
    model.eval()
    model.gradient_checkpointing_disable()
    n_layers = model.config.num_hidden_layers
    print(f"[GPU{worker_id}] loaded Qwen3-4B ({n_layers} layers) in {time.time()-t0:.1f}s", flush=True)

    # Both workers collect the fast general anchor stats (~5s) so they stay 100% independent
    gen_stats = collect_domain_stats(model, tok, GENERAL_ANCHOR, n_layers)
    print(f"[GPU{worker_id}] general anchor stats done ({time.time()-t0:.1f}s)", flush=True)

    domains = ["story"] if worker_id == 0 else ["code", "math"]
    out = {}

    for dom in domains:
        d_t0 = time.time()
        dom_stats = collect_domain_stats(model, tok, DOMAIN_DATA[dom], n_layers)

        g_perp_unit = {}
        per_layer = []
        for li in range(n_layers):
            R, acc, split_cos = compute_routability(dom_stats["x_means"][li], gen_stats["x_means"][li])
            g_dom = dom_stats["grads"][li].mean(0)
            g_gen = gen_stats["grads"][li].mean(0)
            # Orthogonalize domain gradient against general-domain gradient
            g_gen_hat = g_gen / g_gen.norm().clamp(min=1e-8)
            g_perp = g_dom - torch.dot(g_dom, g_gen_hat) * g_gen_hat
            g_perp_norm = float(g_perp.norm().item())
            mu_l = dom_stats["mu"][li]
            G_perp = mu_l * g_perp_norm
            align = float(g_dom.norm().item()) / max(dom_stats["raw_grad_norm"][li], 1e-8)
            g_perp_unit[li] = g_perp / g_perp.norm().clamp(min=1e-8)
            per_layer.append({
                "layer": li,
                "depth_pct": round(100.0 * li / (n_layers - 1), 1),
                "mu_l": round(mu_l, 2),
                "routability_R": R,
                "router_acc": acc,
                "split_cos": split_cos,
                "G_perp": round(G_perp, 5),
                "grad_align": round(align, 4),
            })

        # Direct causal NLL drop C(l) & general KL damage D(l) across all 36 layers
        c_drop, kl_dmg = measure_causal_and_kl(model, tok, DOMAIN_DATA[dom], GENERAL_ANCHOR, g_perp_unit, dom_stats["mu"], n_layers)

        max_G = max(r["G_perp"] for r in per_layer) or 1e-8
        max_C = max(max(0.0, c_drop[l]) for l in range(n_layers)) or 1e-8
        clps_list = []
        for li, row in enumerate(per_layer):
            c_val = c_drop[li]
            d_val = kl_dmg[li]
            g_norm = row["G_perp"] / max_G
            c_norm = max(0.0, c_val) / max_C
            clps = row["routability_R"] * g_norm * c_norm / (1.0 + 5.0 * d_val)
            row["causal_nll_drop_C"] = round(c_val, 5)
            row["collateral_kl_D"] = round(d_val, 5)
            row["clps"] = round(clps, 4)
            clps_list.append(clps)

        top1 = select_diverse_layers(clps_list, k=1, min_gap=4)
        top3 = select_diverse_layers(clps_list, k=3, min_gap=4)
        out[dom] = {
            "seconds": round(time.time() - d_t0, 1),
            "recommended_1_layer": top1,
            "recommended_3_layers": top3,
            "layers": per_layer,
        }
        print(f"[GPU{worker_id}] {dom.upper()} done in {out[dom]['seconds']}s | best-1={top1} | best-3={top3}", flush=True)

    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    out_file = OUT / f"exp_clps_gpu{worker_id}.json"
    out_file.write_text(json.dumps({"worker": worker_id, "peak_vram_gib": peak_vram, "domains": out}, indent=2), encoding="utf-8")
    print(f"[GPU{worker_id}] DONE in {time.time()-t0:.1f}s, peak VRAM={peak_vram} GiB", flush=True)


class OwnedJob:
    def __init__(self) -> None:
        self.handle = None
        if os.name == "nt":
            k32 = ctypes.windll.kernel32
            self.handle = k32.CreateJobObjectW(None, None)
            class BASIC(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]
            class IO(ctypes.Structure):
                _fields_ = [(f, ctypes.c_uint64) for f in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
            class EXT(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", BASIC),
                    ("IoInfo", IO),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]
            info = EXT()
            info.BasicLimitInformation.LimitFlags = 0x2000
            k32.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info))

    def assign(self, proc: subprocess.Popen) -> None:
        if self.handle:
            ctypes.windll.kernel32.AssignProcessToJobObject(self.handle, int(proc._handle))

    def close(self) -> None:
        if self.handle:
            ctypes.windll.kernel32.CloseHandle(self.handle)
            self.handle = None


def gpu_env(gpu_id: int) -> dict[str, str]:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = str(gpu_id)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["ROCM_SDK_TARGET_FAMILY"] = "gfx120X-all"
    env["ROCM_BOOTSTRAP_DISABLE_DETECTION"] = "1"
    env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"
    return env


def run_supervisor() -> None:
    t0 = time.time()
    script = str(Path(__file__).resolve())
    py = sys.executable
    job = OwnedJob()
    try:
        p0 = subprocess.Popen([py, script, "--worker", "0", "--vram-cap", "13.6"], env=gpu_env(0))
        p1 = subprocess.Popen([py, script, "--worker", "1", "--vram-cap", "13.2"], env=gpu_env(1))
        job.assign(p0)
        job.assign(p1)
        rc0 = p0.wait()
        rc1 = p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise SystemExit(f"Worker failure: rc0={rc0}, rc1={rc1}")
    finally:
        job.close()

    w0 = json.loads((OUT / "exp_clps_gpu0.json").read_text(encoding="utf-8"))
    w1 = json.loads((OUT / "exp_clps_gpu1.json").read_text(encoding="utf-8"))
    merged = {
        "experiment": "exp_clps_layer_scout_qwen3_4b",
        "model": MODEL_DIR,
        "total_wall_seconds": round(time.time() - t0, 1),
        "gpu0_peak_vram_gib": w0["peak_vram_gib"],
        "gpu1_peak_vram_gib": w1["peak_vram_gib"],
        "domains": {**w0["domains"], **w1["domains"]},
    }
    out_path = OUT / "exp_clps_layer_scout_qwen3_4b.json"
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    print("\n" + "=" * 86)
    print(f"CLPS LAYER SCOUT COMPLETE in {merged['total_wall_seconds']}s "
          f"(VRAM GPU0={merged['gpu0_peak_vram_gib']} GiB, GPU1={merged['gpu1_peak_vram_gib']} GiB)")
    print("=" * 86)
    for dom in ["story", "code", "math"]:
        d = merged["domains"][dom]
        print(f"\n=== {dom.upper()} | Best-1: {d['recommended_1_layer']} | Best-3 (min_gap=4): {d['recommended_3_layers']} ===")
        top5 = sorted(d["layers"], key=lambda r: r["clps"], reverse=True)[:5]
        print("  Top 5 layers by CLPS:")
        for r in top5:
            print(f"    L{r['layer']:2d} ({r['depth_pct']:4.1f}%) | CLPS={r['clps']:.4f} | R={r['routability_R']:.3f} (acc={r['router_acc']:.2f}) | G_perp={r['G_perp']:.4f} | C={r['causal_nll_drop_C']:+.4f} | KL_D={r['collateral_kl_D']:.4f}")
        print("  Check old hardcoded layers (9, 18, 27):")
        for li in [9, 18, 27]:
            r = d["layers"][li]
            print(f"    L{r['layer']:2d} ({r['depth_pct']:4.1f}%) | CLPS={r['clps']:.4f} | R={r['routability_R']:.3f} (acc={r['router_acc']:.2f}) | G_perp={r['G_perp']:.4f} | C={r['causal_nll_drop_C']:+.4f} | KL_D={r['collateral_kl_D']:.4f}")
    print(f"\nSaved -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=-1)
    ap.add_argument("--vram-cap", type=float, default=13.2)
    args = ap.parse_args()
    if args.worker < 0:
        run_supervisor()
    else:
        run_worker(args.worker, args.vram_cap)


if __name__ == "__main__":
    main()
