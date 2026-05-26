# HSTU: How Meta Built a Trillion-Parameter Recommender That Actually Scales

*The architecture, the math, the code, and why every RecSys team is suddenly building one*

**Date:** 2026-05-18

**Source:** https://www.mlwhiz.com/p/hstu-how-meta-built-a-trillion-parameter

---

[![](images/hstu-how-meta-built-a-trillion-parameter-7396ae39.png)](<https://substackcdn.com/image/fetch/$s_!yHq9!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F21050ae0-d6b0-4e64-9cdb-c017d983bf85_1501x258.png>)

_Hey, Rahul here! 👋 Each week, I publish long-form ML+AI posts covering ML, AI, and System design for MLwhiz. Paid subscribers also get how-to guides with full code walkthroughs. I publish occasional extra articles. If you’d like to become a paid subscriber, here’s a button for that:_

[ Subscribe now](<https://www.mlwhiz.com/subscribe?>)

[![](images/hstu-how-meta-built-a-trillion-parameter-c01fd871.png)](<https://substackcdn.com/image/fetch/$s_!B1mx!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F9f624f4d-a6b2-4226-808a-e860524c63c7_995x80.png>)

[![HSTU hero](images/hstu-how-meta-built-a-trillion-parameter-87c64f4a.jpeg)](<https://substackcdn.com/image/fetch/$s_!5pvs!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F26ba8291-e5b4-4682-bf7c-4921c9b062aa_2752x1536.jpeg>)

 _This is Part 9c of the RecSys for MLEs series.[In Part 9a, we built GRU4Rec and SASRec from scratch](<https://www.mlwhiz.com/p/rnns-to-transformers-sequential-recommenders>) on the Steam Games dataset and got our hands dirty with sequential recommenders. [In Part 9b, we covered Semantic IDs and TIGER](<https://www.mlwhiz.com/p/semantic-ids-rqvae-generative-recommender>), Google’s clever approach to generative retrieval, where item IDs become a learned token vocabulary. Now we close the arc with the architecture that’s actually running at Meta scale: HSTU._

* * *

Late 2022. You’re an ML engineer on a recommendation team, and you’ve just shipped a beefed-up SASRec model. The metrics look great. Your director walks over and says: _“What if we just scaled this thing? More layers, bigger embeddings, a hundred billion parameters. Like the LLM folks are doing.”_

So you do. And for a while, the model gets better. Then it stops getting better. Then you throw more compute at it and nothing. No improvement. A bigger, slower, more expensive model that performs about the same.

Frustrating, because over in NLP-land the scaling laws are _clean_ : double the compute, get a predictably better model. GPT-3 had proven that. LLaMA was about to prove it again. DLRMs (Deep Learning Recommendation Models)? They kept plateauing. Something was fundamentally broken, and nobody could quite articulate what.

Meta’s answer was **HSTU** (Hierarchical Sequential Transduction Units). 

Here’s what we’ll work through in this post:

  * **The three structural issues** that quietly sabotage standard Transformers when you point them at recommendation data

  * **What HSTU actually consumes** : the fused (item, action) input format, plus the actual training data schema (impression table + history table)

  * **Inside the HSTU block** : three sub-layers, with the math, the code, the intuition, and the diagrams

  * **M-FALCON** : the caching optimization that lets you score 10,000 candidates without recomputing 8,000 history events 10,000 times




By the end, you should understand exactly _why_ HSTU works, _how_ it works, and why every big tech RecSys team is suddenly building one.

* * *

## 1\. Three reasons standard Transformers fail for RecSys

[![Softmax vs SiLU Attention](images/hstu-how-meta-built-a-trillion-parameter-80616c95.png)](<https://substackcdn.com/image/fetch/$s_!hzpz!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F5527b6e5-fb30-4670-89e5-7ec9b60a4e0b_2168x1025.png>)

Three structural mismatches between language data and recommendation data make standard Transformers fail at scale. These are fundamental, not edge cases you can patch with a clever hack.

If you’d like a refresher on [how standard Transformer attention works](<https://www.mlwhiz.com/p/transformers>) before going further, that post will get you up to speed. From here on, I’ll assume you’re comfortable with Q, K, V, softmax, and self-attention.

### Problem 01: non-stationary vocabularies

In NLP, your vocabulary is fixed. “The” is always token 42. “Recommendation” is always token 18,973. The model trains with a stable set of possible next tokens, and that set doesn’t really change between training and serving.

In recommendations, your “vocabulary” is the entire item catalog, and that catalog is constantly changing. New videos go live every second on Reels. A trending creator didn’t exist yesterday. The model you trained last Tuesday has never seen most of the items it’s being asked to score on a Friday.

**Softmax was designed for a fixed vocabulary with stable class boundaries.** It’s _defined_ over a set of mutually exclusive classes that sum to 1. When the set of possible “next tokens” is a moving target, when items appear and disappear from the catalog every minute, the softmax assumption starts to silently misbehave. The probability mass keeps getting redistributed among the items the model happens to have seen, which is not the same set as the items it needs to recommend.

This is a much bigger deal than it sounds. Almost every metric you care about (CTR, watch time, retention) depends on the model surfacing _new_ items that the user will love. If your normalization assumes a stable world, you’re starting from a broken assumption.
