/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_VOICE_SERVICE_WS: string
  readonly VITE_VOICE_SERVICE_REST: string
  readonly VITE_BEARER_TOKEN: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
