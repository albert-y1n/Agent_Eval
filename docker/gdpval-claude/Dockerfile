ARG CLAUDE_CODE_VERSION=2.1.187

FROM node:20-bookworm-slim AS claude
ARG CLAUDE_CODE_VERSION
RUN npm config set registry https://registry.npmmirror.com \
    && npm install -g "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"

FROM gdpval-deepseek:paper-v1
USER root
COPY --from=claude /usr/local/ /usr/local/
RUN node --version && claude --version
USER appuser
ENV HOME=/home/appuser \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
    DISABLE_AUTOUPDATER=1 \
    DISABLE_TELEMETRY=1 \
    DISABLE_UPDATES=1
WORKDIR /workspace
