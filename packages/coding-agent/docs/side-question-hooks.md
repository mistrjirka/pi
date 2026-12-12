# Request hooks and temporary side questions

Generic side questions copy completed conversation context and make a separate,
tool-free request. They do not execute the main session's payload/header callbacks
or append their answer to its transcript.

By default, registering `before_provider_request` or `before_provider_headers`
blocks generic side questions and cache-aware compaction. Skipping an unknown
hook could omit a prompt filter, routing field, or required header.

## Declare observers

A hook that only records timings, counters, or logs can declare itself an observer:

```ts
pi.on("before_provider_request", (_event, ctx) => {
  recordRequestStarted(ctx.sessionManager.getSessionId());
}, { kind: "observer" });
```

This is an explicit contract: observers must not mutate or replace the payload
or headers. They continue to run on ordinary requests. Side questions do not run
them, so a side question cannot update the main request's timing or recovery state.

## Scope transformations to selected providers

A provider-specific transform can declare a non-empty list of selected providers for which it runs:

```ts
pi.on("before_provider_headers", (event, ctx) => {
  event.headers["x-custom-session"] = ctx.sessionManager.getSessionId();
}, { kind: "transform", providers: ["custom-provider"] });
```

The scope uses `ctx.model.provider`, the provider selected in the session.
For a virtual model, this is its selected provider, not a physical provider chosen
by routing. The runner skips the transform when the selected provider is outside
the list.

This transform blocks generic side questions while `custom-provider` is selected.
It does not block them when another provider is selected. An omitted metadata
argument still means a potentially transforming hook for every provider.

Both declarations are available only on `before_provider_request` and
`before_provider_headers`. Each registration has its own declaration and
unsubscribe function, even when two registrations use the same callback.

Native providers with their own isolated side-question implementation keep their
existing behavior. Context hooks, incomplete tool results, stale sessions, and
provider capability checks retain their existing restrictions.
