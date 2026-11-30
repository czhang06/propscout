/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** "1" for the public demo build: jersey avatars instead of NBA headshots, no sportsbook odds. */
  readonly VITE_PUBLIC_DEMO?: string;
}
