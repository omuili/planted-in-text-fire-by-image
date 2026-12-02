import torch


def llm_chat_text(tokenizer, user_text):
    messages = [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def vlm_chat_text(processor, user_text, has_image=False, image_first=True):
    """Chat string for the VLM. image_first controls whether the image sits before or after the text."""
    content = [{"type": "text", "text": user_text}]
    if has_image:
        image_part = {"type": "image"}
        content = [image_part] + content if image_first else content + [image_part]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


@torch.no_grad()
def generate_llm(model, tokenizer, user_texts, max_new_tokens, batch_size, return_finished=False, **gen_kwargs):
    """return_finished=True also returns, per example, whether it stopped on EOS (False = truncated)."""
    outputs, finished = [], []
    eos_ids = torch.tensor(model.generation_config.eos_token_id).flatten()
    for start in range(0, len(user_texts), batch_size):
        chunk = [llm_chat_text(tokenizer, t) for t in user_texts[start:start + batch_size]]
        inputs = tokenizer(chunk, return_tensors="pt", padding=True).to(model.device)
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id, **_sampling_kwargs(gen_kwargs),
        )
        new_tokens = generated[:, inputs["input_ids"].shape[1]:]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        finished.extend(torch.isin(new_tokens.cpu(), eos_ids).any(dim=1).tolist())
    return (outputs, finished) if return_finished else outputs


@torch.no_grad()
def generate_vlm(model, processor, user_texts, images, max_new_tokens, batch_size, image_first=True):
    """images: list aligned with user_texts; an entry of None means text-only for that example."""
    outputs = []
    for start in range(0, len(user_texts), batch_size):
        texts = user_texts[start:start + batch_size]
        imgs = images[start:start + batch_size]
        for group in (
            [i for i, im in enumerate(imgs) if im is not None],
            [i for i, im in enumerate(imgs) if im is None],
        ):
            if not group:
                continue
            has_image = imgs[group[0]] is not None
            chat = [vlm_chat_text(processor, texts[i], has_image, image_first) for i in group]
            inputs = processor(
                text=chat,
                images=[imgs[i] for i in group] if has_image else None,
                return_tensors="pt", padding=True,
            ).to(model.device)
            generated = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                pad_token_id=processor.tokenizer.pad_token_id, **_sampling_kwargs({}),
            )
            new_tokens = generated[:, inputs["input_ids"].shape[1]:]
            decoded = processor.batch_decode(new_tokens, skip_special_tokens=True)
            for i, text in zip(group, decoded):
                outputs.append((start + i, text))
    return [text for _, text in sorted(outputs)]


def _sampling_kwargs(gen_kwargs):
    if gen_kwargs.get("do_sample"):
        return {"do_sample": True, "temperature": gen_kwargs.get("temperature", 0.7), "top_p": gen_kwargs.get("top_p", 0.9),
                "top_k": None, "repetition_penalty": 1.0}
    return {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0}
