# Consumer Guide

Practical guidance for projects integrating `local-inference-pool`. Based on lessons learned in [prompt-prix](https://github.com/shanevcantwell/prompt-prix).

## 1. Waiting for a slot and returning it

**Before enqueueing**, `submit(model_id)` checks the cached inventories. If no server advertises any models, it raises `NoModelsAvailableError`. If valid manifests advertise only other models, it raises `ModelNotAvailableError`. If the last server advertising that model drops it **after enqueueing**, the dispatcher does not repeat this preflight. The call can stay queued until its deadline (`DispatcherTimeoutError`), or indefinitely with `timeout=None`. The default is 60 seconds per submission, not a timer that resets on progress or a timeout for your inference call.

**Once `submit()` returns a URL**, you own one slot on that server. The same applies to a non-`None` result from `find_and_acquire()`. If `submit()` raises on timeout or cancellation instead, the dispatcher handles cleanup; do not release anything. After a grant, release even on cancellation, and for streaming requests hold the slot until you finish or close the stream.

Normally call `release_server(url)`. If a transport failure warrants taking that server out of rotation, call `report_server_error(url, error)` **instead**: it clears the advertised models, stores the error and releases one slot. Neither method checks who owns the slot. Calling both can release another request's slot.

```python
import httpx

async def chat(dispatcher, client: httpx.AsyncClient, model_id, messages):
    connection_error = None
    url = await dispatcher.submit(model_id)
    try:
        response = await client.post(
            f"{url}/v1/chat/completions",
            json={"model": model_id, "messages": messages},
        )
        response.raise_for_status()
        return response.json()
    except httpx.ConnectError as exc:
        connection_error = exc
        raise
    finally:
        if connection_error is None:
            dispatcher.pool.release_server(url)
        else:
            dispatcher.pool.report_server_error(url, str(connection_error))
```

This example reports only a failure to connect. Success, an HTTP error response, invalid response JSON and caller cancellation all take the ordinary release path. A reported server can advertise models again on a later successful manifest refresh.

## 2. `find_and_acquire()` Is Sync for a Reason

Server selection is atomic within one event loop tick. No `await` between "check availability" and "increment slot counter" means no race window.

**Thread safety implication:** If your application has multiple threads each with their own event loop, do not share a single pool instance across threads. Either:
- One pool per event loop, or
- Wrap pool access in a `threading.Lock`

This is the thread safety bridge mentioned in ADR-068.

## 3. Warmup Is Your Responsibility

The pool doesn't know whether you care about latency measurement. If you do, send a throwaway completion before your timed batch to absorb JIT model load time (~30-45s on LM Studio):

```python
# Before timed work for this model
await your_http_call(url, messages=[{"role": "user", "content": "Respond with only 'pong'"}], max_tokens=8)
```

This must happen **before** the timed call, which means the orchestration layer — not the library — is the right place. The library can't do it without baking in transport assumptions.

### Why warmup matters

Without warmup, the first request to a cold model carries the full JIT load penalty in its latency measurement. Worse, if multiple requests arrive while the model is loading, they may timeout instantly — LM Studio can't serve requests during a model load.

## 4. Gate Submissions Per Model

If you `create_task` for all work items at once, async scheduling defeats model-first ordering. The event loop doesn't respect list order — it dispatches tasks as servers free up, which causes model interleaving and unnecessary VRAM swaps.

**Do this:**
```python
for model_id in models:
    await warmup(model_id)
    tasks = [create_task(work) for work in items_for_this_model]
    await drain(tasks)  # All of model A finishes before model B starts
```

**Not this:**
```python
tasks = [create_task(work) for work in all_items]  # Model interleaving
await drain(tasks)
```

The VRAM swap cost (~30-60s) almost always exceeds the tail-idle cost of gating (one inference duration on the last batch item).

## 5. `current_model` Resets on Full Drain

When `active_requests` drops to zero, `current_model` goes to `None`. The server is free for any model. If your application has idle periods between batches, the guard resets naturally — no stale state to worry about.

## 6. What to serve at `/v1/models`

`await pool.refresh_all_manifests()` sends `GET {server_url}/v1/models` to each configured server, with `Authorization: Bearer <api_key>` if that server has a nonempty key. Return a successful response with a JSON object whose `data` is an array of objects with **string** IDs, e.g. `{"data":[{"id":"qwen2.5-7b"}]}`. `{"data":[]}` advertises no models. The call updates each server's `available_models` and returns `None`. Advertised means available for routing, not necessarily loaded in memory.

The parser in `v0.6.0` and `v0.7.0` is not a schema validator:

- Extra fields are ignored. Missing `data` looks like `{"data":[]}`: an empty list with `last_refresh_error=None`.
- A present `id` is copied without a type check. A numeric ID can enter the cache unchanged; an unhashable ID can break the later inventory union. Do not rely on this tolerance or expect coercion to a string.
- Invalid JSON, `data: null`, or an entry missing `id` clears the **whole list for that server** and sets `last_refresh_error`, as do HTTP status and connection failures. Inspect per-server state rather than treating a completed refresh as proof that all manifests were valid.

## 7. Pin to a Tag

Pin your Git dependency to the tag tested by your application, not `@main`. The admission and slot-cleanup behavior above applies to `v0.6.0` and `v0.7.0`; catch the exception types rather than matching diagnostic text, which differs between tags.
