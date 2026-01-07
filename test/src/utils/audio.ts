/**
 * Audio utility functions for Voice Service Test UI
 * Handles PCM16 conversion, base64 encoding, and audio playback
 * Based on PRD WebSocket specification for voice service
 */

/**
 * Convert ArrayBuffer to base64 string
 * Used for encoding PCM16 audio data for WebSocket transmission
 */
export function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let i = 0; i < bytes.byteLength; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

/**
 * Convert base64 string to ArrayBuffer
 * Used for decoding TTS audio data from WebSocket
 */
export function base64ToArrayBuffer(base64: string): ArrayBuffer {
  const binaryString = atob(base64);
  const bytes = new Uint8Array(binaryString.length);
  for (let i = 0; i < binaryString.length; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes.buffer;
}

/**
 * Resample Float32Array from source sample rate to target sample rate
 * Uses linear interpolation for simplicity
 */
export function resampleFloat32(
  inputArray: Float32Array, 
  sourceSampleRate: number, 
  targetSampleRate: number
): Float32Array {
  if (sourceSampleRate === targetSampleRate) {
    return inputArray;
  }
  
  const ratio = sourceSampleRate / targetSampleRate;
  const outputLength = Math.floor(inputArray.length / ratio);
  const outputArray = new Float32Array(outputLength);
  
  for (let i = 0; i < outputLength; i++) {
    const sourceIndex = i * ratio;
    const index = Math.floor(sourceIndex);
    const fraction = sourceIndex - index;
    
    if (index + 1 < inputArray.length) {
      // Linear interpolation
      outputArray[i] = inputArray[index] * (1 - fraction) + inputArray[index + 1] * fraction;
    } else {
      outputArray[i] = inputArray[index] || 0;
    }
  }
  
  return outputArray;
}

/**
 * Convert Float32Array audio data to PCM16 ArrayBuffer
 * MediaRecorder provides Float32 data, but voice service expects PCM16
 */
export function float32ToPcm16(float32Array: Float32Array): ArrayBuffer {
  const pcm16Array = new Int16Array(float32Array.length);
  
  for (let i = 0; i < float32Array.length; i++) {
    // Clamp to [-1, 1] and convert to 16-bit signed integer
    const sample = Math.max(-1, Math.min(1, float32Array[i]));
    pcm16Array[i] = sample < 0 ? sample * 32768 : sample * 32767;
  }
  
  return pcm16Array.buffer;
}

/**
 * Convert PCM16 ArrayBuffer to Float32Array for Web Audio API
 */
export function pcm16ToFloat32(buffer: ArrayBuffer): Float32Array {
  const pcm16Array = new Int16Array(buffer);
  const float32Array = new Float32Array(pcm16Array.length);
  
  for (let i = 0; i < pcm16Array.length; i++) {
    float32Array[i] = pcm16Array[i] / (pcm16Array[i] < 0 ? 32768 : 32767);
  }
  
  return float32Array;
}

/**
 * Audio context for playback (singleton pattern)
 */
let audioContext: AudioContext | null = null;

/**
 * Currently playing audio source (for duplicate prevention)
 */
let currentAudioSource: AudioBufferSourceNode | null = null;

/**
 * Get or create audio context for playback
 */
function getAudioContext(): AudioContext {
  if (!audioContext) {
    audioContext = new (window.AudioContext || (window as any).webkitAudioContext)();
  }
  
  // Resume context if suspended (required for user gesture)
  if (audioContext.state === 'suspended') {
    audioContext.resume();
  }
  
  return audioContext;
}

/**
 * Play PCM16 audio data from base64 string
 * Used for playing TTS audio chunks received from voice service
 * FIXED: Prevents duplicate/overlapping playback by stopping previous audio
 */
export async function playPcmAudio(base64: string, sampleRate = 16000): Promise<void> {
  try {
    // Stop any currently playing TTS audio to prevent duplicates
    if (currentAudioSource) {
      try {
        currentAudioSource.stop();
        currentAudioSource.disconnect();
      } catch (e) {
        // Ignore errors when stopping already-finished audio
      }
      currentAudioSource = null;
    }
    
    const arrayBuffer = base64ToArrayBuffer(base64);
    const float32Data = pcm16ToFloat32(arrayBuffer);
    
    const audioCtx = getAudioContext();
    const audioBuffer = audioCtx.createBuffer(1, float32Data.length, sampleRate);
    
    // Copy data to audio buffer
    audioBuffer.getChannelData(0).set(float32Data);
    
    // Create and play audio source
    const source = audioCtx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(audioCtx.destination);
    
    // Track current audio source for duplicate prevention
    currentAudioSource = source;
    
    // Clean up when audio finishes
    source.onended = () => {
      if (currentAudioSource === source) {
        currentAudioSource = null;
      }
    };
    
    source.start();
    
    console.log(`🔊 TTS playback started: ${float32Data.length} samples at ${sampleRate}Hz`);
    
  } catch (error) {
    console.error('Failed to play PCM audio:', error);
    throw error;
  }
}

/**
 * Audio recording manager using MediaRecorder
 * Converts audio to PCM16 and sends chunks every 150ms as per requirement
 */
export class AudioRecorder {
  private audioContext: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private processor: ScriptProcessorNode | null = null;
  private isRecording = false;
  private onAudioChunk?: (_chunk: string, _timestamp: number) => void;

  constructor(onAudioChunk: (_chunk: string, _timestamp: number) => void) {
    this.onAudioChunk = onAudioChunk;
  }

  /**
   * Start recording audio from microphone
   */
  async startRecording(): Promise<void> {
    try {
      // Request microphone access
      this.stream = await navigator.mediaDevices.getUserMedia({ 
        audio: {
          channelCount: 1,
          sampleRate: 16000,
          echoCancellation: true,
          noiseSuppression: true
        }
      });

      // Create audio context for processing
      this.audioContext = new AudioContext({ sampleRate: 16000 });
      const actualSampleRate = this.audioContext.sampleRate;
      const source = this.audioContext.createMediaStreamSource(this.stream);
      
      // Log actual sample rate for debugging
      console.log(`🎙️ Audio context sample rate: ${actualSampleRate}Hz (requested 16000Hz)`)
      console.log(`🎙️ Resampling ${actualSampleRate !== 16000 ? 'ENABLED' : 'NOT NEEDED'}`);
      
      // Create processor for real-time audio processing
      this.processor = this.audioContext.createScriptProcessor(2048, 1, 1);
      
      let audioBuffer: Float32Array[] = [];
      let lastChunkTime = Date.now();
      const CHUNK_INTERVAL = 150; // Send chunks every 150ms as required

      this.processor.onaudioprocess = (event) => {
        if (!this.isRecording) return;

        const inputBuffer = event.inputBuffer;
        const channelData = inputBuffer.getChannelData(0);
        audioBuffer.push(new Float32Array(channelData));

        const now = Date.now();
        if (now - lastChunkTime >= CHUNK_INTERVAL) {
          // Combine buffered audio
          const totalLength = audioBuffer.reduce((sum, buffer) => sum + buffer.length, 0);
          const combinedBuffer = new Float32Array(totalLength);
          
          let offset = 0;
          audioBuffer.forEach(buffer => {
            combinedBuffer.set(buffer, offset);
            offset += buffer.length;
          });

          // Resample to 16kHz if needed (common issue: browser gives 48kHz despite request)
          const resampledBuffer = actualSampleRate !== 16000 
            ? resampleFloat32(combinedBuffer, actualSampleRate, 16000)
            : combinedBuffer;

          // Convert to PCM16 and encode as base64
          const pcm16Buffer = float32ToPcm16(resampledBuffer);
          const base64Chunk = arrayBufferToBase64(pcm16Buffer);

          // Log chunk info for debugging
          console.log(`🎙️ Sending audio chunk: ${resampledBuffer.length} samples (${base64Chunk.length} base64 chars)`);

          // Send chunk via callback
          this.onAudioChunk?.(base64Chunk, now);

          // Reset buffer
          audioBuffer = [];
          lastChunkTime = now;
        }
      };

      // Connect the processor
      source.connect(this.processor);
      this.processor.connect(this.audioContext.destination);

      this.isRecording = true;
      console.log('Audio recording started');

    } catch (error) {
      console.error('Failed to start recording:', error);
      throw error;
    }
  }

  /**
   * Stop recording audio
   */
  stopRecording(): void {
    this.isRecording = false;

    if (this.processor) {
      this.processor.disconnect();
      this.processor = null;
    }

    if (this.audioContext) {
      this.audioContext.close();
      this.audioContext = null;
    }

    if (this.stream) {
      this.stream.getTracks().forEach(track => track.stop());
      this.stream = null;
    }

    console.log('Audio recording stopped');
  }

  /**
   * Check if currently recording
   */
  get recording(): boolean {
    return this.isRecording;
  }
}
