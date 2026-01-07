# Voice Service Test UI

**TEST-ONLY**: Minimal UI harness for testing the Emotion-Aware Voice Service

This is a self-contained React application that provides a simple interface to test the voice service's WebSocket and REST endpoints according to PRD specifications.

## Features

- **WebSocket Connection**: Real-time bidirectional communication with voice service
- **Audio Recording**: Capture microphone audio and send PCM16 chunks every 150ms
- **Live Transcript**: Display partial and final ASR results in real-time
- **Emotion Detection**: Show current emotion state with confidence levels (debounced 300-500ms)
- **TTS Playback**: Play streamed audio from voice service
- **Debug Logging**: Comprehensive logs for connection and message debugging

## Quick Start

### 1. Prerequisites

Ensure the voice service is running:

```bash
# In the parent voice directory
python3 run_dev.py
# Or manually: BEARER_TOKEN=test_token python3 main.py
```

### 2. Install Dependencies

```bash
cd test
npm install
```

### 3. Configure Environment (Optional)

Copy the example environment file and customize if needed:

```bash
cp env.example .env
```

Default configuration connects to:
- WebSocket: `ws://localhost:8000/voice`  
- REST API: `http://localhost:8000/api/v1`
- Bearer Token: `test_token`

### 4. Run the Test UI

```bash
npm run dev
```

The UI will be available at `http://localhost:5173`

## Environment Configuration

### Local Development (CPU)
```bash
VITE_VOICE_SERVICE_WS=ws://localhost:8000/voice
VITE_VOICE_SERVICE_REST=http://localhost:8000/api/v1
VITE_BEARER_TOKEN=test_token
```

### Local Development (GPU) 
```bash
VITE_VOICE_SERVICE_WS=ws://localhost:8000/voice?profile=gpu
VITE_VOICE_SERVICE_REST=http://localhost:8000/api/v1
VITE_BEARER_TOKEN=test_token
```

### Cloud GPU Instance
```bash
VITE_VOICE_SERVICE_WS=wss://your-cloud-instance.com/voice?profile=gpu
VITE_VOICE_SERVICE_REST=https://your-cloud-instance.com/api/v1
VITE_BEARER_TOKEN=your_production_token
```

## Usage Instructions

### 1. Connect to Voice Service

1. Click **"Connect"** to establish WebSocket connection
2. Status will show "CONNECTED" when successful
3. Check debug logs for connection details

### 2. Test TTS (Optional)

1. Click **"Test TTS"** to verify REST API connectivity
2. Should play a test audio sample
3. Check logs for HTTP response details

### 3. Record and Process Voice

1. Click **"Start Recording"** to begin audio capture
2. Speak into your microphone
3. Watch live transcript appear (partial results in blue italic)
4. Observe emotion detection updates
5. Click **"Stop Recording"** to end session
6. TTS audio will play back automatically

### 4. Monitor Results

- **Live Transcript**: Shows ASR results in real-time
- **Emotion State**: Current emotion with confidence bar
- **Debug Logs**: Detailed connection and processing logs

## Debugging Connection Issues

### WebSocket Connection Fails

1. **Check voice service is running**: `curl http://localhost:8000/api/v1/health`
2. **Verify bearer token**: Must match voice service `BEARER_TOKEN`
3. **Check browser console**: Look for CORS or security errors
4. **Verify URL format**: Use `ws://` for HTTP, `wss://` for HTTPS

### Audio Recording Fails

1. **Grant microphone permissions**: Browser will prompt for access
2. **Check HTTPS requirement**: Some browsers require HTTPS for microphone
3. **Verify audio format**: Uses 16kHz mono PCM as per PRD specs
4. **Check debug logs**: Look for MediaRecorder errors

### No Audio Playback

1. **Check browser audio policy**: May require user interaction first
2. **Verify TTS chunks**: Look for base64 audio data in logs
3. **Test with "Test TTS"**: Verify REST endpoint works
4. **Check audio format**: PCM16 to Float32 conversion

### Poor Emotion Detection

1. **Check confidence levels**: Low confidence defaults to "neutral"
2. **Verify audio quality**: Clear speech works better
3. **Allow processing time**: SER takes time for accurate results
4. **Check debouncing**: Emotion updates are debounced 400ms

## Message Flow (Per PRD)

### Client → Server (WebSocket)
```json
{"type": "chunk", "pcm16": "base64...", "timeMs": 1234}
{"type": "eos"}
```

### Server → Client (WebSocket)  
```json
{"type": "asr", "text": "hello there", "partial": true}
{"type": "ser", "emotion": "happy", "confidence": 0.76}
{"type": "tts", "audio": "base64..."}
```

### REST TTS Request
```json
POST /api/v1/tts
{
  "text": "How are you?", 
  "emotion": "happy"
}
```

## Architecture

```
Browser Microphone → MediaRecorder → PCM16 → Base64 → WebSocket → Voice Service
                                                                         ↓
                                            VAD → ASR → SER → TTS
                                                                         ↓
Browser Audio API ← Float32 ← PCM16 ← Base64 ← WebSocket ← Voice Service
```

## Performance Expectations

Based on PRD targets:
- **First TTS audio frame**: ≤600ms (GPU), ≤1.2s (CPU)
- **ASR partial latency**: ≤300ms  
- **SER processing**: ≤200ms per utterance
- **Audio chunking**: 150ms intervals
- **Emotion debouncing**: 400ms to prevent UI jitter

## Troubleshooting Common Issues

### "WebSocket connection failed"
- Ensure voice service is running on correct port
- Check bearer token matches service configuration
- Verify no firewall blocking connections

### "Recording failed"
- Grant microphone permissions in browser
- Try using HTTPS instead of HTTP
- Check for conflicting audio applications

### "No transcript appearing"  
- Speak clearly into microphone
- Check audio levels (browser dev tools)
- Verify WebSocket messages in debug logs

### "Emotion always shows neutral"
- Speak with more expression
- Check confidence levels (may be below 0.55 threshold)
- Allow more processing time

### "No audio playback"
- Click somewhere in the page first (browser audio policy)
- Check browser audio is not muted
- Verify TTS chunks in debug logs

## Development Commands

```bash
# Install dependencies
npm install

# Start development server
npm run dev

# Build for production
npm run build

# Preview production build  
npm run preview

# Type checking
npm run type-check
```

## Project Structure

```
test/
├── src/
│   ├── App.tsx           # Main UI component
│   ├── utils/
│   │   └── audio.ts      # Audio processing utilities
│   ├── main.tsx          # React entry point
│   └── index.css         # Tailwind CSS
├── package.json          # Dependencies and scripts
├── vite.config.ts        # Vite configuration
├── tailwind.config.js    # Tailwind CSS config
└── README.md             # This file
```

## Important Notes

- **TEST-ONLY**: This UI is for testing purposes only, not production use
- **Audio Permissions**: Browser will request microphone access
- **CORS**: May need HTTPS for full functionality depending on browser
- **Performance**: Audio processing is CPU intensive, performance varies by device
- **Cleanup**: WebSocket and audio resources are properly cleaned up on unmount

## Support

If you encounter issues:

1. Check the debug logs in the UI
2. Verify voice service is running and accessible
3. Check browser console for JavaScript errors
4. Ensure all environment variables are configured correctly
5. Test with "Test TTS" button to verify basic connectivity
