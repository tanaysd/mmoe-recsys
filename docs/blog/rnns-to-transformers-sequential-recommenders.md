# From RNNs to Transformers: Building Sequential Recommenders (Part 1)

*RecSys Series Part 9a: Implementing GRU4Rec and SASRec on Steam Games — with production deployment patterns*

**Date:** 2026-04-18

**Source:** https://www.mlwhiz.com/p/rnns-to-transformers-sequential-recommenders

---

[![](images/rnns-to-transformers-sequential-recommenders-7396ae39.png)](<https://substackcdn.com/image/fetch/$s_!yHq9!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F21050ae0-d6b0-4e64-9cdb-c017d983bf85_1501x258.png>)

_Hey, Rahul here! 👋 Each week, I publish long-form ML+AI posts covering ML, AI, and System design for MLwhiz. Paid subscribers also get how-to guides with full code walkthroughs. I publish occasional extra articles. If you’d like to become a paid subscriber, here’s a button for that:_

[ Subscribe now](<https://www.mlwhiz.com/subscribe?>)

[![](images/rnns-to-transformers-sequential-recommenders-c01fd871.png)](<https://substackcdn.com/image/fetch/$s_!B1mx!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F9f624f4d-a6b2-4226-808a-e860524c63c7_995x80.png>)

Every tech revolution follows the same pattern. First, we solve the problem one way. Then, we realize we’ve been solving the _wrong_ problem.

**Natural language processing:** we spent a decade on classification (sentiment, NER, QA as pick-the-right-answer). 

**Then GPT said:** generation subsumes classification. Just generate the output.

Recommendation systems are having their moment right now. We spent years building the pipeline that would retrieve 10K candidates with Two-Tower, score 1K with a ranker, re-rank the top 100. _**But what if the recommender could just generate the next item directly?**_ That’s where this series is headed.

But you can’t understand the generative revolution without understanding what came before it. 

In this two-part post, we’ll trace the full evolution: _**how RNNs first cracked sequential recommendation, how Transformers took over, and ultimately how generative models are rewriting the rules entirely.**_

This is **Part 1** — covering 

  * GRU4Rec (2016), 

  * SASRec (2018), 

  * the BERT4Rec controversy, and 

  * production deployment patterns. 




Part 2 will cover Semantic IDs, TIGER, HSTU, and who’s deploying generative recommenders in production today.

Let’s dive in!

* * *

## 1\. The Sequential Problem: Why Order Matters

[![Static CF vs Sequential Recommendation](images/rnns-to-transformers-sequential-recommenders-a97ee2db.png)](<https://substackcdn.com/image/fetch/$s_!dWff!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F69d139ac-6af5-447f-a16b-e33431f33cac_2076x569.png>)

Let’s say that you just finished watching _Inception_. Netflix recommends _Interstellar_. You watch it. Next up: _Arrival_.

As you can see this watching order is not random. This is not just “you like sci-fi” and so are watching sci-fi movies. 

There’s a **trajectory here**. The recommender is following your path through Christopher Nolan’s mind-bending sci-fi catalog — what you watched _second might_ change what you should see _third_.

In [the first post of this series, we covered collaborative filtering](<https://www.mlwhiz.com/p/the-recommenders-playbook-algorithms>), which treats user history as an unordered matrix — a bag of items. So, if you watched _[Inception, Interstellar, Arrival]_ , traditional CF treats that the same as _[Arrival, Inception, Interstellar]_. But the order you watched them in tells you something completely different about what to recommend next.

Sequential models fixed that. They learned to predict not just “what you might like” but “what comes next.”

### Formalising the Problem

Given a sequence of items a user has interacted with:

**[i₁, i₂, i₃, ..., iₙ]**

Predict the next item: **iₙ₊₁**

This formulation applies across domains: 

  * E-commerce: product browsing → purchase prediction 

  * Streaming: watch history → next video 

  * Music: listening sequence → next song 

  * News: reading pattern → next article




### The Benchmark: Steam Games Dataset

For this post, we’ll use the **Steam Games** dataset — a rich gaming interaction dataset from UCSD’s repository for building our models: 

  * **67,287 users** (raw) → **56,808 users** (after 5-core filtering) 

  * **32,133 games** (raw) → **6,382 games** (after 5-core filtering) 

  * **2,235,453 interactions** (playtime > 1 hour) 

  * Average sequence length: 39.4 games (median: 26) 




**5-core filtering** is a technique that removes all users and items with fewer than 5 interactions, applied iteratively until every remaining user and item has at least 5. It’s a standard preprocessing step in RecSys research to eliminate extreme cold-start cases (users who tried one game, games nobody played) that add noise without enough signal to learn from.

Now let’s see how different architectures tackle sequential prediction.

* * *

## 2\. GRU4Rec — When RNNs Met Recommendations (2016)

[![GRU4Rec Architecture](images/rnns-to-transformers-sequential-recommenders-1a6f3179.png)](<https://substackcdn.com/image/fetch/$s_!hbkG!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F88f6a116-966a-457b-b886-a84994ca6ad0_778x2368.png>)

In 2016, Gravity R&D published “[Session-based Recommendations with Recurrent Neural Networks](<https://arxiv.org/abs/1511.06939>)” at ICLR. First major work applying RNNs to sequential recommendation. It dominated the field for nearly two years.
