#!/usr/bin/env python3
"""Apply mgx mobile-layout & internal-ellipsis patches to llama.cpp's ui/apps/chat tree.

Fixes two upstream issues on narrow phone screens (320px-430px):
1. Ensures the ChatForm action bar never pushes the Send button or reasoning trigger off-screen
   (fixes upstream invalid `calc(100vw-4rem)` CSS and adds `min-w-0 flex-1` / `shrink-0`).
2. Renders the mobile model selector label with a pure-CSS internal (middle) ellipsis so both the
   head and tail of long model names (e.g. `Muse-G…Uncensored`) remain visible alongside the badge.
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])


def patch_file(rel: str, replacements: list[tuple[str, str]]) -> None:
    p = root / rel
    text = p.read_text(encoding="utf-8")
    for old, new in replacements:
        if old not in text:
            raise RuntimeError(f"Pattern not found in {rel}:\n{old[:200]}")
        text = text.replace(old, new, 1)
    p.write_text(text, encoding="utf-8")
    print(f"patched {rel}")


# 1. ChatFormActions.svelte: shrinkable model-controls slot, non-shrinking + / Send buttons
patch_file(
    "src/lib/components/app/chat/ChatForm/ChatFormActions/ChatFormActions.svelte",
    [
        (
            "inline ? 'contents' : 'flex w-full items-center gap-3',",
            "inline ? 'contents' : 'flex w-full min-w-0 items-center gap-2 md:gap-3',",
        ),
        (
            "<div class={['flex items-center gap-2', inline ? 'order-first' : 'mr-auto']}>",
            "<div class={['flex shrink-0 items-center gap-2', inline ? 'order-first' : 'mr-auto']}>",
        ),
        (
            'class="flex items-center gap-0.5 md:gap-1.5"',
            'class="flex min-w-0 flex-1 items-center justify-end gap-0.5 overflow-hidden md:gap-1.5"',
        ),
        (
            '<!-- the model selector and its reasoning trigger -->\n\t\t\t\t<div class="flex items-center gap-0">',
            '<!-- the model selector and its reasoning trigger -->\n\t\t\t\t<div class="flex min-w-0 max-w-full flex-1 items-center justify-end gap-0.5 overflow-hidden">',
        ),
    ],
)

# 2. ChatFormActionSubmit.svelte: Send button must NEVER shrink or clip off-screen
patch_file(
    "src/lib/components/app/chat/ChatForm/ChatFormActions/ChatFormActionSubmit.svelte",
    [
        (
            "'md:size-8 size-9 rounded-full p-0',",
            "'md:size-8 size-9 shrink-0 rounded-full p-0',",
        ),
    ],
)

# 3. ChatFormActionReasoning.svelte: keep reasoning effort trigger shrink-0 and compact on mobile
patch_file(
    "src/lib/components/app/chat/ChatForm/ChatFormActions/ChatFormActionReasoning.svelte",
    [
        (
            'class="h-auto gap-1 rounded-sm bg-transparent! px-1.5 py-1 text-body-sm font-normal backdrop-blur-none! max-md:h-8"',
            'class="h-auto shrink-0 gap-1 rounded-sm bg-transparent! px-1.5 py-1 text-body-sm font-normal whitespace-nowrap backdrop-blur-none! max-md:h-8"',
        ),
        (
            'class="-mr-px h-6 min-w-6 gap-1 rounded-sm bg-transparent px-1.5 py-0 text-body-sm font-normal backdrop-blur-none! hover:bg-muted-foreground/15 data-[state=open]:bg-muted-foreground/15"',
            'class="-mr-px h-6 min-w-6 shrink-0 gap-1 rounded-sm bg-transparent px-1.5 py-0 text-body-sm font-normal whitespace-nowrap backdrop-blur-none! hover:bg-muted-foreground/15 data-[state=open]:bg-muted-foreground/15"',
        ),
    ],
)

# 4. ModelsSelector.svelte: fix invalid calc(100vw-4rem), allow shrinking, add internal ellipsis on mobile
patch_file(
    "src/lib/components/app/models/ModelsSelector/ModelsSelector.svelte",
    [
        (
            "import { useModelsSelector } from '#lib/hooks/use-models-selector.svelte.ts';",
            "import { useModelsSelector } from '#lib/hooks/use-models-selector.svelte.ts';\n\timport { ModelsService } from '#lib/services/models.service.ts';",
        ),
        (
            """\t/** A phone's trigger: a finger's size, and the body text a phone reads. */
\tconst MODEL_TRIGGER_PHONE_CLASS = $derived([
\t\t'relative max-md:gap-1.5 max-md:text-body-sm',
\t\t// as a key of the chat form it is as tall and as round as the keys beside it
\t\ttriggerVariant === 'ghost'
\t\t\t? 'max-md:h-9 max-md:rounded-full max-md:px-3.5'
\t\t\t: 'max-md:h-8 max-md:px-2.25'
\t]);""",
            """\t/** A phone's trigger: fits cleanly between + and Send with internal-ellipsis shrinking. */
\tconst MODEL_TRIGGER_PHONE_CLASS = $derived([
\t\t'relative min-w-0 max-w-full shrink overflow-hidden max-md:gap-1.5 max-md:text-body-sm',
\t\t// as a key of the chat form it is as tall and as round as the keys beside it
\t\ttriggerVariant === 'ghost'
\t\t\t? 'max-md:h-9 max-md:rounded-full max-md:px-2.5'
\t\t\t: 'max-md:h-8 max-md:px-2.25'
\t]);

\tfunction splitMiddleName(raw: string): { head: string; tail: string } | null {
\t\tif (raw.length <= 14) return null;
\t\tconst dash = raw.lastIndexOf('-');
\t\tif (dash >= 4 && raw.length - dash - 1 >= 3 && raw.length - dash - 1 <= 11) {
\t\t\treturn { head: raw.slice(0, dash + 1), tail: raw.slice(dash + 1) };
\t\t}
\t\tconst tailLen = Math.min(7, Math.floor(raw.length / 2));
\t\treturn { head: raw.slice(0, raw.length - tailLen), tail: raw.slice(raw.length - tailLen) };
\t}""",
        ),
        (
            """{#snippet selectorTriggerInner()}
\t<span class="{MODEL_TRIGGER_CONTENT_CLASS} flex min-w-0 items-center gap-0.5">
\t\t{#if selectedOption}
\t\t\t<ModelId
\t\t\t\tclass="min-w-0 overflow-hidden"
\t\t\t\tdraftSidecars={showTriggerBadges ? selectedOption.draftSidecars : []}
\t\t\t\thideOrgName={!showOrgName || isDefaultOrgModel(selectedOption.model)}
\t\t\t\thideQuantization={!showTriggerBadges}
\t\t\t\thideTags
\t\t\t\tmodelId={selectedOption.model}
\t\t\t\tshowDraftQuant
\t\t\t/>
\t\t{:else}
\t\t\t<span class="min-w-0 font-medium">Select model</span>
\t\t{/if}
\t</span>""",
            """{#snippet selectorTriggerInner()}
\t<span class="{MODEL_TRIGGER_CONTENT_CLASS} flex min-w-0 max-w-full items-center gap-1.5 overflow-hidden">
\t\t{#if selectedOption}
\t\t\t{#if isMobile}
\t\t\t\t{@const parsed = ModelsService.parseModelId(selectedOption.model)}
\t\t\t\t{@const displayName = parsed.modelName ?? selectedOption.model}
\t\t\t\t{@const mid = splitMiddleName(displayName)}
\t\t\t\t{#if mid}
\t\t\t\t\t<span
\t\t\t\t\t\tclass="inline-flex min-w-0 flex-1 items-baseline overflow-hidden whitespace-nowrap font-medium"
\t\t\t\t\t\ttitle={selectedOption.model}
\t\t\t\t\t>
\t\t\t\t\t\t<span class="min-w-0 truncate">{mid.head}</span><span class="shrink-0">{mid.tail}</span>
\t\t\t\t\t</span>
\t\t\t\t{:else}
\t\t\t\t\t<span class="min-w-0 truncate font-medium" title={selectedOption.model}>{displayName}</span>
\t\t\t\t{/if}
\t\t\t\t{#if parsed.params}
\t\t\t\t\t<span class="shrink-0 rounded-full border border-border/70 px-1.5 py-0.25 text-[11px] leading-tight text-muted-foreground">
\t\t\t\t\t\t{parsed.params}
\t\t\t\t\t</span>
\t\t\t\t{/if}
\t\t\t{:else}
\t\t\t\t<ModelId
\t\t\t\t\tclass="min-w-0 overflow-hidden"
\t\t\t\t\tdraftSidecars={showTriggerBadges ? selectedOption.draftSidecars : []}
\t\t\t\t\thideOrgName={!showOrgName || isDefaultOrgModel(selectedOption.model)}
\t\t\t\t\thideQuantization={!showTriggerBadges}
\t\t\t\t\thideTags
\t\t\t\t\tmodelId={selectedOption.model}
\t\t\t\t\tshowDraftQuant
\t\t\t\t/>
\t\t\t{/if}
\t\t{:else}
\t\t\t<span class="min-w-0 font-medium">Select model</span>
\t\t{/if}
\t</span>""",
        ),
        (
            '\t\t\tstyle="max-width: min(calc(100vw-4rem), 32rem)"',
            '\t\t\tstyle="flex: 0 1 auto; min-width: 0; max-width: 100%;"',
        ),
        (
            '\t\tstyle="max-width: min(calc(100vw-4rem), 32rem)"',
            '\t\tstyle="flex: 0 1 auto; min-width: 0; max-width: 100%;"',
        ),
    ],
)

# 5. settings-advanced-layout.constants.ts: expose Sampling & Penalties directly in Settings (desktop + mobile)
patch_file(
    "src/lib/constants/settings-advanced-layout.constants.ts",
    [
        (
            "import Code from '@lucide/svelte/icons/code';",
            "import Code from '@lucide/svelte/icons/code';\nimport Funnel from '@lucide/svelte/icons/funnel';",
        ),
        (
            "const HIDDEN_REGISTRY_SLUGS: readonly string[] = [SETTINGS_SECTION_SLUGS.SAMPLING_PENALTIES];",
            "const HIDDEN_REGISTRY_SLUGS: readonly string[] = [];",
        ),
        (
            "\t{\n\t\tgroups: [\n\t\t\t{ keys: [SETTINGS_KEYS.SEARCH_HUGGING_FACE_MODELS], title: 'Hugging Face' },",
            """\t{
\t\tgroups: [
\t\t\t{
\t\t\t\tkeys: [
\t\t\t\t\tSETTINGS_KEYS.TEMPERATURE,
\t\t\t\t\tSETTINGS_KEYS.TOP_P,
\t\t\t\t\tSETTINGS_KEYS.TOP_K,
\t\t\t\t\tSETTINGS_KEYS.MIN_P,
\t\t\t\t\tSETTINGS_KEYS.MAX_TOKENS
\t\t\t\t],
\t\t\t\ttitle: 'Sampling'
\t\t\t},
\t\t\t{
\t\t\t\tkeys: [
\t\t\t\t\tSETTINGS_KEYS.REPEAT_PENALTY,
\t\t\t\t\tSETTINGS_KEYS.REPEAT_LAST_N,
\t\t\t\t\tSETTINGS_KEYS.PRESENCE_PENALTY,
\t\t\t\t\tSETTINGS_KEYS.FREQUENCY_PENALTY
\t\t\t\t],
\t\t\t\ttitle: 'Penalties'
\t\t\t},
\t\t\t{
\t\t\t\tisAdvanced: true,
\t\t\t\tkeys: [
\t\t\t\t\tSETTINGS_KEYS.SAMPLERS,
\t\t\t\t\tSETTINGS_KEYS.TYP_P,
\t\t\t\t\tSETTINGS_KEYS.DYNATEMP_RANGE,
\t\t\t\t\tSETTINGS_KEYS.DYNATEMP_EXPONENT,
\t\t\t\t\tSETTINGS_KEYS.XTC_PROBABILITY,
\t\t\t\t\tSETTINGS_KEYS.XTC_THRESHOLD,
\t\t\t\t\tSETTINGS_KEYS.DRY_MULTIPLIER,
\t\t\t\t\tSETTINGS_KEYS.DRY_BASE,
\t\t\t\t\tSETTINGS_KEYS.DRY_ALLOWED_LENGTH,
\t\t\t\t\tSETTINGS_KEYS.DRY_PENALTY_LAST_N,
\t\t\t\t\tSETTINGS_KEYS.BACKEND_SAMPLING
\t\t\t\t],
\t\t\t\ttitle: 'Advanced samplers'
\t\t\t}
\t\t],
\t\ticon: Funnel,
\t\tslug: SETTINGS_SECTION_SLUGS.SAMPLING_PENALTIES,
\t\ttitle: SETTINGS_SECTION_TITLES.SAMPLING_PENALTIES
\t},
\t{
\t\tgroups: [
\t\t\t{ keys: [SETTINGS_KEYS.SEARCH_HUGGING_FACE_MODELS], title: 'Hugging Face' },""",
        ),
    ],
)
