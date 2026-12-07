import { Type } from 'typebox';

function redact(value, key) {
    if (typeof value === 'string') return value.replaceAll(key, '[redacted]');
    if (Array.isArray(value)) return value.map(item => redact(item, key));
    if (value && typeof value === 'object') {
        return Object.fromEntries(Object.entries(value).map(
            ([name, item]) => [redact(name, key), redact(item, key)]));
    }
    return value;
}

export default function (pi) {
    const key = process.env.VMI_AGENT_API_KEY;
    if (key) {
        pi.on('message_end', event => ({ message: redact(event.message, key) }));
    }
    pi.registerTool({
        name: 'vmi_panel',
        label: 'VMI panel',
        description: 'Inspect workbench operations or propose a panel job. The workbench checks user authorization. '
            + 'Use describe first to learn the named parameters and defaults. '
            + 'Use inspect with the view ID supplied by a read-only panel preview. '
            + 'Use measure with a linked job ID and the measurement parameters listed by describe. '
            + 'Use status with the job ID returned after approval. Use wait to follow a running job. '
            + 'If wait returns a checkpoint, tell the user what to confirm in the app. '
            + 'Pass absolute file paths and completed job IDs to panel operations. On a shared server, paths inside the container '
            + 'are /workspace and /datasets. Proposals without a matching authorization open a review in the browser.',
        parameters: Type.Object({
            action: Type.Union(['describe', 'inspect', 'measure', 'propose', 'status', 'wait'].map(action => Type.Literal(action))),
            operation: Type.Optional(Type.String()),
            parameters: Type.Optional(Type.Record(Type.String(), Type.Unknown())),
            job_id: Type.Optional(Type.String()),
            view_id: Type.Optional(Type.String({description: 'Use the supplied view ID when proposing an operation from the active panel view.'})),
        }),
        async execute(_id, params, signal, _onUpdate, ctx) {
            const payload = JSON.stringify(params);
            if (payload.length > 8192) throw new Error('Keep the panel request under 8192 characters.');
            const value = await ctx.ui.input('VMI panel operation', payload, {
                timeout: 300000, signal,
            });
            return {
                content: [{ type: 'text', text: value ?? 'The request was dismissed or timed out.' }],
                details: {},
            };
        },
    });
}
