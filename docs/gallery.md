# Caption gallery

Held-out COCO val2017 test images (never seen in training or checkpoint selection). Unless noted, captions come from the best model (cross-attention, frozen GPT-2, beam 3). *Human* is the first of the five COCO reference captions.

## Successes

| <img src="../results/m4/gallery/images/000000007088.jpg" width="260"> | <img src="../results/m4/gallery/images/000000060347.jpg" width="260"> | <img src="../results/m4/gallery/images/000000033759.jpg" width="260"> |
|---|---|---|
| **Model:** A little girl holding an umbrella in the rain.<br>*Human:* A little girl is holding an umbrella on a wet day.<br><sub>CIDEr 4.98 · CLIPScore 0.73</sub> | **Model:** A man sitting on a bench in a forest.<br>*Human:* A man sitting on the park bench in the forest<br><sub>CIDEr 4.83 · CLIPScore 0.81</sub> | **Model:** A boy swinging a bat at a baseball.<br>*Human:* A boy swinging a baseball bat at a game.<br><sub>CIDEr 3.84 · CLIPScore 0.70</sub> |

| <img src="../results/m4/gallery/images/000000106389.jpg" width="260"> | <img src="../results/m4/gallery/images/000000059386.jpg" width="260"> | <img src="../results/m4/gallery/images/000000088462.jpg" width="260"> |
|---|---|---|
| **Model:** A cat sitting on a chair in a room.<br>*Human:* A tabby cat siting on an orange chair<br><sub>CIDEr 3.19 · CLIPScore 0.72</sub> | **Model:** A group of giraffes in a field near a tree.<br>*Human:* A group of giraffes stand together feeding on leaves in a large park.<br><sub>CIDEr 2.81 · CLIPScore 0.74</sub> | **Model:** A large yellow school bus driving down a street.<br>*Human:* A large yellow school bus stopping on a road.<br><sub>CIDEr 2.76 · CLIPScore 0.71</sub> |

| <img src="../results/m4/gallery/images/000000017029.jpg" width="260"> | <img src="../results/m4/gallery/images/000000032811.jpg" width="260"> | <img src="../results/m4/gallery/images/000000044068.jpg" width="260"> |
|---|---|---|
| **Model:** A dog jumping in the air to catch a Frisbee.<br>*Human:* a dog jumping to catch a frisbee in a yard<br><sub>CIDEr 2.60 · CLIPScore 0.78</sub> | **Model:** A bird is sitting in a window of a boat.<br>*Human:* A bird resting outside of a boat window.<br><sub>CIDEr 2.46 · CLIPScore 0.76</sub> | **Model:** A stuffed teddy bear sitting on a chair.<br>*Human:* A brown teddy bear sitting in a red chair.<br><sub>CIDEr 3.19 · CLIPScore 0.80</sub> |

## Random sample (not curated)

| <img src="../results/m4/gallery/images/000000035682.jpg" width="260"> | <img src="../results/m4/gallery/images/000000115885.jpg" width="260"> | <img src="../results/m4/gallery/images/000000015660.jpg" width="260"> |
|---|---|---|
| **Model:** A man sitting at a table with a box of doughnuts.<br>*Human:* Eating a donut makes for a quick and easy breakfast.<br><sub>CIDEr 1.18 · CLIPScore 0.67</sub> | **Model:** A cat is sitting on top of a laptop computer.<br>*Human:* A brown, white and black cat looking at a laptop.<br><sub>CIDEr 1.97 · CLIPScore 0.62</sub> | **Model:** A man on a surf board surfing in the ocean.<br>*Human:* there is a man on a surf board in the ocean<br><sub>CIDEr 1.19 · CLIPScore 0.52</sub> |

| <img src="../results/m4/gallery/images/000000045596.jpg" width="260"> | <img src="../results/m4/gallery/images/000000078843.jpg" width="260"> | <img src="../results/m4/gallery/images/000000005060.jpg" width="260"> |
|---|---|---|
| **Model:** A group of people walking down a sidewalk.<br>*Human:* A view A large metal structure near the side of a building<br><sub>CIDEr 0.00 · CLIPScore 0.49</sub> | **Model:** A man and a woman kissing in a room.<br>*Human:* A young man kissing the top of a young woman's head.<br><sub>CIDEr 1.04 · CLIPScore 0.48</sub> | **Model:** A man sits in front of a mirror in front of a mirror.<br>*Human:* A man in green shirt with cellphone reflecting in a mirror.<br><sub>CIDEr 0.80 · CLIPScore 0.77</sub> |

| <img src="../results/m4/gallery/images/000000007511.jpg" width="260"> | <img src="../results/m4/gallery/images/000000098633.jpg" width="260"> |
|---|---|
| **Model:** A man on a beach flying a kite.<br>*Human:* A man is flying a kite at the beach.<br><sub>CIDEr 2.11 · CLIPScore 0.74</sub> | **Model:** A cake topped with a slice of cake.<br>*Human:* A white piece of cake sitting on top of a plate.<br><sub>CIDEr 0.58 · CLIPScore 0.58</sub> |

## Failure modes

| <img src="../results/m4/gallery/images/000000041888.jpg" width="260"> | <img src="../results/m4/gallery/images/000000054931.jpg" width="260"> | <img src="../results/m4/gallery/images/000000079651.jpg" width="260"> |
|---|---|---|
| **Wrong object** (guinea fowl on dry grass called zebras)<br>**Model:** A group of zebras sitting on a grassy hillside.<br>*Human:* Three birds walking around a dry grass field.<br><sub>CIDEr 0.00 · CLIPScore 0.34</sub> | **Wrong object** (the horse and rope become a striped raccoon)<br>**Model:** A woman is holding a brown and white striped raccoon.<br>*Human:* a woman with a rope leading a horse<br><sub>CIDEr 0.17 · CLIPScore 0.37</sub> | **Hallucinated people** (bottles and bananas, no people at all)<br>**Model:** A group of five people are sitting next to each other.<br>*Human:* a close up of two bananas with bottles in the background<br><sub>CIDEr 0.05 · CLIPScore 0.37</sub> |

| <img src="../results/m4/gallery/images/000000086483.jpg" width="260"> | <img src="../results/m4/gallery/images/000000023751.jpg" width="260"> | <img src="../results/m4/gallery/images/000000025393.jpg" width="260"> |
|---|---|---|
| **Invented text** (the sign says ABBEY ROAD NW8, not No Smoking)<br>**Model:** A sign on the side of a road that says "No Smoking" on it.<br>*Human:* There is a sign in front of a brick house.<br><sub>CIDEr 0.60 · CLIPScore 0.36</sub> | **Statue read as a person** (a statue holding a kite (high CLIPScore 0.85 despite the error))<br>**Model:** A person flying a kite in front of a building.<br>*Human:* A statue of a person holding an kite next to a child.<br><sub>CIDEr 2.38 · CLIPScore 0.85</sub> | **Wrong gender** (two men in ties described as a man and a woman)<br>**Model:** A man and a woman walking down a street.<br>*Human:* a couple of men in ties are outside<br><sub>CIDEr 0.27 · CLIPScore 0.50</sub> |

| <img src="../results/m4/gallery/images/000000052413.jpg" width="260"> | <img src="../results/m4/gallery/images/000000051326.jpg" width="260"> |
|---|---|
| **Repetition loop** (decoder falls into a loop on an unusual close-up)<br>**Model:** A woman holding up a hand holding up a hand holding up a hand holding up a hand holding up a hand holding up a finger.<br>*Human:* A child holding a pink toy cell phone with "Princess Aurora" inside it.<br><sub>CIDEr 0.00 · CLIPScore 0.37</sub> | **Out of distribution** (carved jack-o-lanterns with flowers become a rainbow flag)<br>**Model:** A group of friends is holding up a rainbow flag.<br>*Human:* Three decorated, carved jack-o-lanterns, one with pink flowers and a vase inside it<br><sub>CIDEr 0.01 · CLIPScore 0.13</sub> |

## Six models on the same image (beam 3)

<img src="../results/m4/gallery/images/000000088462.jpg" width="300">

| Setting | Caption |
|---|---|
| Cross-attn / full FT | A yellow school bus driving down a street. |
| Cross-attn / LoRA | A yellow school bus driving down a street. |
| Cross-attn / frozen | A large yellow school bus driving down a street. |
| Prefix / full FT | A yellow school bus driving down a street. |
| Prefix / LoRA | A red school bus driving down a street. |
| Prefix / frozen | A red school bus is parked on a street. |
| *Human* | A large yellow school bus stopping on a road. |

<img src="../results/m4/gallery/images/000000013597.jpg" width="300">

| Setting | Caption |
|---|---|
| Cross-attn / full FT | A piece of cake on a plate with a fork. |
| Cross-attn / LoRA | A piece of chocolate cake sitting on top of a plate. |
| Cross-attn / frozen | A piece of chocolate cake sitting on top of a plate. |
| Prefix / full FT | A piece of cake with a knife sticking out of it. |
| Prefix / LoRA | A slice of chocolate cake sitting on top of a plate. |
| Prefix / frozen | A slice of chocolate cake on a plate. |
| *Human* | A piece of chocolate cake on a plate. |

<img src="../results/m4/gallery/images/000000050638.jpg" width="300">

| Setting | Caption |
|---|---|
| Cross-attn / full FT | A young boy holding a teddy bear in a field. |
| Cross-attn / LoRA | A young boy holding a stuffed animal in his arms. |
| Cross-attn / frozen | A young boy holding a teddy bear in a field. |
| Prefix / full FT | A little boy walking down a dirt path with a teddy bear. |
| Prefix / LoRA | A young boy is walking down a grassy field. |
| Prefix / frozen | A young boy holding a small teddy bear. |
| *Human* | A boy carries a stuffed animal as he walks beside some flowers. |

<img src="../results/m4/gallery/images/000000059386.jpg" width="300">

| Setting | Caption |
|---|---|
| Cross-attn / full FT | A group of giraffe standing next to each other. |
| Cross-attn / LoRA | A group of giraffe standing next to each other in a field. |
| Cross-attn / frozen | A group of giraffes in a field near a tree. |
| Prefix / full FT | A group of giraffes in a field with trees in the background. |
| Prefix / LoRA | A group of giraffes standing in a field. |
| Prefix / frozen | A group of giraffes are standing in a field. |
| *Human* | A group of giraffes stand together feeding on leaves in a large park. |

## Decoding settings on the same image (cross-attention, full fine-tuning)

<img src="../results/m4/gallery/images/000000017029.jpg" width="300">

| Setting | Caption |
|---|---|
| Greedy | A dog jumping in the air catching a frisbee. |
| Beam 3 | A dog jumping in the air catching a frisbee. |
| Beam 10 | A dog jumping in the air to catch a frisbee. |
| Nucleus p=0.9 | A person jumping up in the air catching a frisbee in the air |
| Sampling T=1.0 | A young black dog jumping up to catch a frisbee on the ground. |
| Sampling T=1.5 | a hold a dog chasing black bear off people |
| *Human* | a dog jumping to catch a frisbee in a yard |

<img src="../results/m4/gallery/images/000000062025.jpg" width="300">

| Setting | Caption |
|---|---|
| Greedy | A bathroom with a sink, toilet and mirror. |
| Beam 3 | A bathroom with a toilet and sink. |
| Beam 10 | A bathroom with a toilet and sink. |
| Nucleus p=0.9 | A bathroom that has white urinals in it |
| Sampling T=1.0 | Tax bathroom with two sinks and a toilet. |
| Sampling T=1.5 | A bathroom coat that has flowers and bath pans in please Sign both cheese into fabric and urban pill pretondesmia windowrise link |
| *Human* | An image of a hotel bathroom that is ugly. |

<img src="../results/m4/gallery/images/000000007511.jpg" width="300">

| Setting | Caption |
|---|---|
| Greedy | A man flying a kite on a beach. |
| Beam 3 | A man flying a kite on a beach. |
| Beam 10 | A man on a beach flying a kite. |
| Nucleus p=0.9 | A man on a beach throwing a kite at an on a beach. |
| Sampling T=1.0 | a man flying a kite at an outdoor beach |
| Sampling T=1.5 | Insideumbunchime alien equipment flying around in the ocean |
| *Human* | A man is flying a kite at the beach. |

