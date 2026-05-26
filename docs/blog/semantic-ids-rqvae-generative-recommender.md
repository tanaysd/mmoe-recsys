# From Random IDs to Semantic IDs: Building a Generative Recommender from Scratch

*RecSys Series Part 9b: Implementing RQVAE and TIGER on the Steam Games dataset with Qwen embeddings*

**Date:** 2026-05-09

**Source:** https://www.mlwhiz.com/p/semantic-ids-rqvae-generative-recommender

---

[![](images/semantic-ids-rqvae-generative-recommender-7396ae39.png)](<https://substackcdn.com/image/fetch/$s_!yHq9!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F21050ae0-d6b0-4e64-9cdb-c017d983bf85_1501x258.png>)

_Hey, Rahul here! 👋 Each week, I publish long-form ML+AI posts covering ML, AI, and System design for MLwhiz. Paid subscribers also get how-to guides with full code walkthroughs. I publish occasional extra articles. If you’d like to become a paid subscriber, here’s a button for that:_

[ Subscribe now](<https://www.mlwhiz.com/subscribe?>)

[![](images/semantic-ids-rqvae-generative-recommender-c01fd871.png)](<https://substackcdn.com/image/fetch/$s_!B1mx!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F9f624f4d-a6b2-4226-808a-e860524c63c7_995x80.png>)

[![child building an four boxes](images/semantic-ids-rqvae-generative-recommender-55adea54.png)](<https://images.unsplash.com/photo-1484820540004-14229fe36ca4?crop=entropy&cs=tinysrgb&fit=max&fm=jpg&ixid=M3wzMDAzMzh8MHwxfHNlYXJjaHwyN3x8YmxvY2tzfGVufDB8fHx8MTc3ODI5MjUwN3ww&ixlib=rb-4.1.0&q=80&w=1080>)Photo by [Markus Spiske](<https://unsplash.com/@markusspiske>) on [Unsplash](<https://unsplash.com>)

At the end of [Part 1](<https://www.mlwhiz.com/p/rnns-to-transformers-sequential-recommenders>), I left you with a question: _**What if items had semantic identifiers that captured their content?**_

That question sounds innocent enough, but it’s actually the hinge point for the entire generative recommender revolution we are going to be talking about in this post. And it is very interesting to say the least.

So, we built GRU4Rec and SASRec on the Steam Games dataset in our previous post. But both those models treat items as arbitrary integers. The model sees “Item 4,271 → Item 8,903 → Item 2,156” and learns some sort of statistical patterns between these numbers. 

The thing we need to note is that everything about what these games actually _are_ — their genre, their developer, their visual style, the _reason_ a player moves from one to the next — lives entirely outside the model. That is a pretty big opportunity to work on.

Now imagine if every item carried an ID that _meant_ something. Similar games naturally share ID prefixes. _**A brand-new title gets a meaningful ID the moment it’s published — before anyone plays it.**_ The recommender can reason about games it’s never seen just from their ID, just like a human would by seeing a game’s description or title.

That’s **Semantic IDs**.

And these semantic IDs unlock something bigger →instead of scoring candidates from a retrieved shortlist(which is how SASRec and GRU4Rec work), a model can now _generate_ the next item token by token, the way GPT generates words. 

In this post, we will create a complete pipeline to do exactly that on the same Steam dataset, every game compressed into meaningful tokens using **Residual Quantized VAE** , and a generative recommender(**TIGER**) trained from scratch.

Let’s dive in!

* * *

## 1\. The Problem with Random Item IDs

[![](images/semantic-ids-rqvae-generative-recommender-d58bfc9c.png)](<https://substackcdn.com/image/fetch/$s_!4hDh!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2Fe9a79638-15c2-4cf2-9cf5-5578aebe55e8_2956x1084.png>)

Just think about how SASRec works for a second - A user plays [Counter-Strike, Portal, Half-Life 2]. The model looks up the embedding for each game, runs self-attention, and predicts the next game. So far, so good.

But what does the model actually _know_ about Counter-Strike? Nothing. It’s just item ID 4,271. The model has no idea it’s a first-person shooter made by Valve in 2004. 

This creates three problems that compound in production:

  1. **No knowledge sharing.** If 10,000 users play Counter-Strike → Team Fortress 2, the model learns that specific transition. But it learns _nothing_ about why they’re related. A new Valve FPS arrives tomorrow, and the model has zero signal for it — even though any human could tell you “people who like Counter-Strike would probably like this.”

  2. **Cold-start is brutal.** New items have brand-new IDs with randomly initialized embeddings. As I covered in my [post on the cold-start problem](<https://www.mlwhiz.com/p/cold-start-problem-recsys-modern-approaches>), this means they need thousands of interactions before the model can meaningfully recommend them. In fast-moving catalogs — think news, short videos, new game releases — items can go stale before the model even learns to recommend them.

  3. **No generalization.** The model memorizes specific ID→ID transitions. It can’t reason about _categories_ of items, _properties_ of items, or _relationships_ between items.




And that’s where semantic IDs could help us.

* * *

## 2\. Semantic IDs: Making Item IDs mean Something

[![](images/semantic-ids-rqvae-generative-recommender-5f6ef3c1.png)](<https://substackcdn.com/image/fetch/$s_!CCZk!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F5e2e8800-bf65-4ac1-b64a-079c1b138c10_1610x680.png>)

Ok, so now we understand why Semantic IDs might be beneficial, let’s see how they are made. The idea behind **Semantic IDs** was introduced in [TIGER](<https://papers.neurips.cc/paper_files/paper/2023/file/20dcab0f14046a5c6b02b61da9f13229-Paper-Conference.pdf>) (Transformer Index for Generative Recommenders) at NeurIPS 2023, and it completely changed how we think about item representation in recommender systems.

The pipeline works in three steps. Here’s what happens to a single game:

[![](images/semantic-ids-rqvae-generative-recommender-00bc307e.png)](<https://substackcdn.com/image/fetch/$s_!ah85!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F84374c63-fea3-4005-972f-b6376ddbea4e_1766x608.png>)

In step 1, we start by getting a content-based embedding of an item using a powerful text encoder. 

Once we have that, we run the RQVAE algorithm in step 2 to generate Semantic IDs of items. (_Don’t worry, we will talk about this in this post. For now, just understand that it gives you some sort of discrete token-based vector given your item embeddings_)

In Step 3, we _generate_ the next item’s Semantic ID token by token, the same way GPT writes one word at a time. It’s not scoring a fixed list; it’s constructing an answer.

Now think about what this structure gives you. Counter-Strike and Half-Life might both get the prefix [42, 187, ...] because they’re both Valve FPS games. A brand-new Valve FPS that launched this morning might then be assigned a similar prefix based purely on its content — and the model already knows what to do with items that start with [42, 187, ...], even though it’s never seen a single player interact with this game.

Remember how in the cold start [post I wrote](<https://www.mlwhiz.com/p/cold-start-problem-recsys-modern-approaches>) about how new items have nothing but their metadata to work with? With Semantic IDs, the metadata _becomes their_ ID. The model doesn’t need thousands of interactions to figure out what a new game is — it already knows, just from reading the ID.

And notice what else changed: we replaced the entire [retrieve→rank→rerank pipeline](<https://www.mlwhiz.com/p/the-recommendation-engine-under-the>) with a single model that generates recommendations directly. At inference time, the decoder uses **beam search** : instead of greedily committing to one token at each level and hoping for the best, it keeps the top B candidates at each step and extends them all in parallel. You end up with a ranked list of complete Semantic IDs, each mapping to a real item. That means you don’t have to worry about maintaining an ANN index, a candidate retrieval stage, and a separate ranker stage. You can get all of this from a single model. 

Now, the magic of this pipeline lives entirely in Step 2 — the RQVAE. That is how we create these semantic IDs. And if the quantization is bad, the Semantic IDs are meaningless, and we’re back to square one. So let’s understand exactly how it works.

* * *

## 3\. How RQVAE Works — The Engine Behind Semantic IDs

[![](images/semantic-ids-rqvae-generative-recommender-47e35fab.png)](<https://substackcdn.com/image/fetch/$s_!bn71!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F1c4277d4-3d19-47ae-bfba-569aa203f16b_1620x974.png>)

**Residual Quantized VAE** sounds intimidating, but the intuition is straightforward. It’s progressive compression — like describing a location with increasing precision.

“North America” tells you the continent. “California” narrows it down. “San Francisco” pins it to a city. Each level adds detail that the previous level didn’t capture. RQVAE does exactly this, but for item embeddings.

Here’s the algorithm. 

**Step 1: Encode.** Take the 1024-dim item embedding and compress it through an encoder network (1024 → 512 → 256 → 128 → 32). It’s easier to follow with concrete numbers, so let’s walk through a simplified example — we will use 4 dimensions instead of 32, but the math is identical.
    
    
    Encoded: [0.8, -0.3, 0.5, 0.1]

**Step 2: Level 1 Quantization.** You have a _codebook_ — a table of 256 learned vectors. Find the one closest to your latent vector:

[![](images/semantic-ids-rqvae-generative-recommender-1cc5f778.png)](<https://substackcdn.com/image/fetch/$s_!g4Y_!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2Fc72486f2-5c73-41d6-a890-8a991fd55605_950x422.png>)
