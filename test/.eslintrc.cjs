module.exports = {
  env: {
    browser: true,
    es2020: true,
    node: true,
  },
  extends: [
    'eslint:recommended',
  ],
  parserOptions: {
    ecmaVersion: 'latest',
    sourceType: 'module',
    ecmaFeatures: {
      jsx: true,
    },
  },
  rules: {
    'no-unused-vars': ['error', { 
      argsIgnorePattern: '^_',
      varsIgnorePattern: '^_',
    }],
    'no-console': 'warn',
    'no-undef': 'off', // Disabled - TypeScript handles this better
  },
  overrides: [
    {
      files: ['**/*.js'],
      env: {
        browser: true,
        worker: true,
      },
      globals: {
        AudioWorkletProcessor: 'readonly',
        registerProcessor: 'readonly',
        currentTime: 'readonly',
        sampleRate: 'readonly',
        outputs: 'readonly',
        parameters: 'readonly',
      },
    },
    {
      files: ['**/*.ts', '**/*.tsx'],
      parser: '@typescript-eslint/parser',
      rules: {
        'no-undef': 'off', // TypeScript handles this
        'no-unused-vars': 'off', // TypeScript handles this better
      },
    },
    {
      files: ['**/*.d.ts'],
      rules: {
        'no-unused-vars': 'off', // Type declarations
      },
    },
  ],
};