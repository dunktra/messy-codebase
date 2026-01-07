/**
 * Test script: Send single high-amplitude PCM16 chunk to server
 * Run in browser console or Node.js
 */

async function testSingleChunk() {
    console.log('🎯 Starting single chunk test...');
    
    // Generate high-amplitude 440Hz tone (2000 samples = 125ms at 16kHz)
    const sampleRate = 16000;
    const samples = 2000;
    const frequency = 440;
    const amplitude = 0.8; // High amplitude
    
    const audioData = new Int16Array(samples);
    for (let i = 0; i < samples; i++) {
        const t = i / sampleRate;
        audioData[i] = Math.sin(2 * Math.PI * frequency * t) * amplitude * 32767;
    }
    
    // Convert to base64
    const uint8Array = new Uint8Array(audioData.buffer);
    const base64Audio = btoa(String.fromCharCode(...uint8Array));
    
    console.log(`📊 Generated audio: ${samples} samples, ${audioData.buffer.byteLength} bytes, ${base64Audio.length} chars base64`);
    console.log(`📊 Max amplitude: ${Math.max(...audioData.map(Math.abs))}`);
    
    try {
        // Connect to WebSocket
        const ws = new WebSocket('ws://localhost:8000/voice?token=default_dev_token&profile=cpu');
        
        ws.onopen = () => {
            console.log('✅ WebSocket connected');
            
            // Send single audio chunk
            const chunk = {
                type: 'chunk',
                pcm16: base64Audio,
                timeMs: Date.now(),
                sampleRate: sampleRate
            };
            
            console.log('📤 Sending audio chunk...', {
                type: chunk.type,
                pcm16Length: chunk.pcm16.length,
                timeMs: chunk.timeMs,
                sampleRate: chunk.sampleRate
            });
            
            ws.send(JSON.stringify(chunk));
            
            // Send EOS after 1 second
            setTimeout(() => {
                console.log('📤 Sending EOS...');
                ws.send(JSON.stringify({ type: 'eos' }));
            }, 1000);
            
            // Close connection after 10 seconds
            setTimeout(() => {
                console.log('🔚 Closing connection');
                ws.close();
            }, 10000);
        };
        
        ws.onmessage = (event) => {
            try {
                const message = JSON.parse(event.data);
                const type = message.type;
                
                if (type === 'asr') {
                    console.log('📥 ASR Response:', {
                        text: message.text,
                        partial: message.partial
                    });
                } else if (type === 'ser') {
                    console.log('📥 SER Response:', {
                        emotion: message.emotion,
                        confidence: message.confidence
                    });
                } else if (type === 'tts') {
                    console.log('📥 TTS Response:', {
                        audioLength: message.audio ? message.audio.length : 0,
                        final: message.final
                    });
                } else if (type === 'error') {
                    console.error('❌ Server Error:', message);
                } else {
                    console.log('📥 Other Response:', message);
                }
            } catch (e) {
                console.error('❌ Failed to parse server message:', event.data);
            }
        };
        
        ws.onerror = (error) => {
            console.error('❌ WebSocket error:', error);
        };
        
        ws.onclose = (event) => {
            console.log('🔚 WebSocket closed:', {
                code: event.code,
                reason: event.reason,
                wasClean: event.wasClean
            });
        };
        
    } catch (error) {
        console.error('❌ Test failed:', error);
    }
}

// For browser: Call directly
// testSingleChunk();

// For Node.js: Export function
if (typeof module !== 'undefined' && module.exports) {
    const WebSocket = require('ws');
    global.WebSocket = WebSocket;
    global.btoa = (str) => Buffer.from(str, 'binary').toString('base64');
    module.exports = { testSingleChunk };
}

console.log('📋 Test ready. Run testSingleChunk() to start.');