/**
 * PCM16 Audio Worklet Processor
 * 
 * Processes audio in 128-frame blocks, accumulates samples in a ring buffer,
 * downsamples to 16kHz, converts to PCM16, and sends chunks every ~100ms.
 * 
 * Compatible with Chrome, Firefox, and Safari with proper timing polyfills.
 */

class PCM16Processor extends AudioWorkletProcessor {
  constructor() {
    super();
    
    console.log('🎙️ PCM16Processor: Constructor called');
    
    // Configuration - OPTIMIZED for real-time streaming (20-40ms frames)
    this.targetSampleRate = 16000;
    this.chunkIntervalMs = 20; // Send chunks every 20ms for optimal streaming
    this.samplesPerChunk = Math.floor(this.targetSampleRate * this.chunkIntervalMs / 1000); // 320 samples (20ms)
    this.minSamplesForChunk = 160; // Minimum samples before sending first chunk (10ms worth)
    
    // Silence detection configuration - INCREASED timeouts
    this.silenceThreshold = 0.01; // Increased threshold for normal speech detection
    this.silenceTimeoutMs = 5000; // Auto-finalize after 5 seconds of silence (increased from 2s)
    this.maxSilentChunks = 15; // Stop after 15 consecutive silent chunks (increased from 10)
    
    // Ring buffer for accumulating samples
    this.ringBufferSize = this.samplesPerChunk * 8; // 8x chunk size for safety
    this.ringBuffer = new Float32Array(this.ringBufferSize);
    this.writeIndex = 0;
    this.readIndex = 0;
    this.samplesInBuffer = 0;
    
    // Timing and state
    this.lastChunkTime = 0;
    this.lastSpeechTime = 0; // Track last time we had speech
    this.isCapturing = false;
    this.isPaused = false; // WebSocket reconnection pause state
    this.processCallCount = 0;
    this.chunksSent = 0;
    this.silentChunkCount = 0;
    this.startTime = 0;
    this.hasValidAudio = false; // Track if we've sent any valid audio
    
    // Performance timing polyfill for AudioWorklet context
    this.getTime = this.createTimingFunction();
    
    // Listen for messages from main thread
    this.port.onmessage = (event) => {
      const { command } = event.data;
      console.log(`🎙️ PCM16Processor: Received command: ${command}`);
      
      switch (command) {
        case 'start':
          this.isCapturing = true;
          this.startTime = this.getTime();
          this.lastChunkTime = 0;
          this.lastSpeechTime = this.getTime();
          this.processCallCount = 0;
          this.chunksSent = 0;
          this.silentChunkCount = 0;
          this.hasValidAudio = false;
          console.log(`🎙️ PCM16Processor: Started capturing at ${this.startTime.toFixed(3)}ms`);
          // Send immediate confirmation
          this.port.postMessage({ type: 'status', message: 'capturing_started' });
          break;
          
        case 'stop':
          const duration = this.getTime() - this.startTime;
          console.log(`🎙️ PCM16Processor: Stopping after ${duration.toFixed(0)}ms - processed ${this.processCallCount} calls, sent ${this.chunksSent} chunks`);
          this.isCapturing = false;
          this.isPaused = false;
          // Flush any remaining samples
          this.flushRemainingChunk();
          console.log('🎙️ PCM16Processor: Stopped capturing');
          break;

        case 'pause':
          console.log('🎙️ PCM16Processor: Pausing audio processing');
          this.isPaused = true;
          this.port.postMessage({ type: 'status', message: 'paused' });
          break;

        case 'resume':
          console.log('🎙️ PCM16Processor: Resuming audio processing');
          this.isPaused = false;
          this.port.postMessage({ type: 'status', message: 'resumed' });
          break;
      }
    };
    
    console.log('🎙️ PCM16Processor: Constructor completed');
  }
  
  /**
   * Create timing function that works in AudioWorklet context
   * Falls back gracefully if performance API not available
   */
  createTimingFunction() {
    // Try different timing sources in order of preference
    if (typeof globalThis !== 'undefined' && globalThis.performance && globalThis.performance.now) {
      console.log('🎙️ PCM16Processor: Using globalThis.performance.now()');
      return () => globalThis.performance.now();
    }
    
    if (typeof performance !== 'undefined' && performance.now) {
      console.log('🎙️ PCM16Processor: Using performance.now()');
      return () => performance.now();
    }
    
    // Fallback to Date.now() (less precise but works everywhere)
    console.log('🎙️ PCM16Processor: Using Date.now() fallback');
    return () => Date.now();
  }
  
  process(inputs, _outputs, _parameters) {
    this.processCallCount++;
    
    // Log every 200 calls to confirm process() is being called
    if (this.processCallCount % 200 === 1) {
      const elapsed = this.getTime() - this.startTime;
      console.log(`🎙️ PCM16Processor: process() call #${this.processCallCount} at ${elapsed.toFixed(0)}ms, isCapturing: ${this.isCapturing}`);
    }
    
    const input = inputs[0];
    
    if (!this.isCapturing || this.isPaused) {
      return true; // Keep processor alive but don't process when paused
    }
    
    if (!input || !input[0] || input[0].length === 0) {
      if (this.processCallCount % 200 === 1) {
        console.warn(`🎙️ PCM16Processor: No input data - input: ${!!input}, input[0]: ${!!input?.[0]}, length: ${input?.[0]?.length}`);
      }
      return true;
    }
    
    const inputChannel = input[0]; // Use first channel (mono)
    const currentTime = this.getTime();
    
    // Add samples to ring buffer
    this.addSamplesToBuffer(inputChannel);
    
    // Initialize lastChunkTime on first meaningful call
    if (this.lastChunkTime === 0) {
      this.lastChunkTime = currentTime;
      console.log(`🎙️ PCM16Processor: Initialized timing at ${currentTime.toFixed(3)}ms`);
    }
    
    // Check if it's time to send a chunk
    const timeSinceLastChunk = currentTime - this.lastChunkTime;
    const minSamples = this.samplesInBuffer < this.samplesPerChunk ? this.minSamplesForChunk : this.samplesPerChunk;
    
    // Send chunk if enough time passed AND we have enough samples
    if (timeSinceLastChunk >= this.chunkIntervalMs && this.samplesInBuffer >= minSamples) {
      console.log(`🎙️ PCM16Processor: Chunk conditions met - time: ${timeSinceLastChunk.toFixed(1)}ms, samples: ${this.samplesInBuffer}/${minSamples}`);
      this.processChunk(currentTime);
      this.lastChunkTime = currentTime;
    }
    
    // Check for silence timeout - auto-finalize if no speech for too long
    if (this.hasValidAudio && (currentTime - this.lastSpeechTime) > this.silenceTimeoutMs) {
      console.log(`🎙️ PCM16Processor: Auto-finalizing due to silence timeout (${currentTime - this.lastSpeechTime}ms since last speech)`);
      this.autoFinalize();
    }
    
    // Stop processing if too many consecutive silent chunks
    if (this.silentChunkCount >= this.maxSilentChunks && !this.hasValidAudio) {
      console.log(`🎙️ PCM16Processor: Stopping due to excessive silence (${this.silentChunkCount} silent chunks)`);
      this.isCapturing = false;
      this.port.postMessage({ type: 'status', message: 'auto_stopped_silence' });
    }
    
    return true;
  }
  
  addSamplesToBuffer(samples) {
    const previousSampleCount = this.samplesInBuffer;
    
    for (let i = 0; i < samples.length; i++) {
      this.ringBuffer[this.writeIndex] = samples[i];
      this.writeIndex = (this.writeIndex + 1) % this.ringBufferSize;
      
      if (this.samplesInBuffer < this.ringBufferSize) {
        this.samplesInBuffer++;
      } else {
        // Buffer overflow, advance read index
        this.readIndex = (this.readIndex + 1) % this.ringBufferSize;
      }
    }
    
    // Log sample accumulation every 2000 samples for debugging
    if (Math.floor(this.samplesInBuffer / 2000) !== Math.floor(previousSampleCount / 2000)) {
      console.log(`🎙️ PCM16Processor: Buffer contains ${this.samplesInBuffer} samples (target: ${this.samplesPerChunk})`);
    }
  }
  
  processChunk(currentTime) {
    // Extract samples from ring buffer
    const samplesToRead = Math.min(this.samplesPerChunk, this.samplesInBuffer);
    const extractedSamples = new Float32Array(samplesToRead);
    
    console.log(`🎙️ PCM16Processor: Processing potential chunk - extracting ${samplesToRead} samples at ${currentTime.toFixed(1)}ms`);
    
    for (let i = 0; i < samplesToRead; i++) {
      extractedSamples[i] = this.ringBuffer[this.readIndex];
      this.readIndex = (this.readIndex + 1) % this.ringBufferSize;
    }
    
    this.samplesInBuffer -= samplesToRead;
    
    // Calculate maximum amplitude for silence filtering
    let maxAmplitude = 0;
    for (let i = 0; i < extractedSamples.length; i++) {
      maxAmplitude = Math.max(maxAmplitude, Math.abs(extractedSamples[i]));
    }
    
    // Calculate amplitude for logging only - DO NOT filter chunks
    
    // Send ALL chunks - no filtering
    this.chunksSent++;
    this.silentChunkCount = 0; // Reset silent chunk counter
    this.lastSpeechTime = currentTime; // Update last speech time
    this.hasValidAudio = true; // Mark that we've had valid audio
    
    // Downsample to 16kHz (if needed)
    const downsampledSamples = this.downsampleTo16k(extractedSamples);
    
    // Normalize audio for stable emotion recognition
    const normalizedSamples = this.normalizeAudioRMS(downsampledSamples);
    
    // Convert to PCM16 little-endian with proper rounding
    const pcm16Data = this.float32ToPCM16(normalizedSamples);
    
    // Send structured PCM16 data to main thread with consistent schema
    const message = {
      type: 'chunk',
      pcm16Buffer: pcm16Data,
      samples: normalizedSamples.length,
      sampleRate: 16000,
      timeMs: Math.floor(currentTime),
      maxAmplitude: maxAmplitude,
      valid: true // Explicit validation flag
    };
    
    this.port.postMessage(message, [pcm16Data]); // Transfer ownership of buffer
    
    if (this.chunksSent === 1) {
      console.log('🚀 first audio_chunk sent');
    }
    if (this.chunksSent % 10 === 0) {
      console.log(`📈 sentChunkCount=${this.chunksSent}`);
    }
    
    console.log(`🎙️ PCM16Processor: ✅ Sent chunk #${this.chunksSent}: ${normalizedSamples.length} samples@16k, maxAmp: ${maxAmplitude.toFixed(4)} (normalized)`);
  }
  
  autoFinalize() {
    console.log(`🎙️ PCM16Processor: Auto-finalizing session - flushing remaining audio and sending EOS`);
    
    // Flush any remaining audio
    if (this.samplesInBuffer > 0) {
      this.flushRemainingChunk();
    }
    
    // Send end-of-speech signal to main thread  
    this.port.postMessage({ type: 'auto_eos', reason: 'silence_timeout' });
    
    // Stop capturing
    this.isCapturing = false;
    this.port.postMessage({ type: 'status', message: 'auto_finalized' });
  }
  
  flushRemainingChunk() {
    if (this.samplesInBuffer > 0) {
      const currentTime = this.getTime();
      
      console.log(`🎙️ PCM16Processor: Flushing remaining ${this.samplesInBuffer} samples`);
      
      // Extract remaining samples
      const extractedSamples = new Float32Array(this.samplesInBuffer);
      
      for (let i = 0; i < this.samplesInBuffer; i++) {
        extractedSamples[i] = this.ringBuffer[this.readIndex];
        this.readIndex = (this.readIndex + 1) % this.ringBufferSize;
      }
      
      // Calculate amplitude for filtering
      let maxAmplitude = 0;
      for (let i = 0; i < extractedSamples.length; i++) {
        maxAmplitude = Math.max(maxAmplitude, Math.abs(extractedSamples[i]));
      }
      
      // Only send final chunk if it has meaningful audio
      if (maxAmplitude >= this.silenceThreshold) {
        // Downsample and convert
        const downsampledSamples = this.downsampleTo16k(extractedSamples);
        const pcm16Data = this.float32ToPCM16(downsampledSamples);
        
        if (pcm16Data && pcm16Data.byteLength > 0) {
          this.chunksSent++;
          
          this.port.postMessage({
            type: 'chunk',
            pcm16Buffer: pcm16Data,
            timeMs: Math.floor(currentTime),
            sampleRate: 16000,
            samples: downsampledSamples.length,
            maxAmplitude: maxAmplitude
          }, [pcm16Data]);
          
          console.log(`🎙️ PCM16Processor: ✅ Flushed final VALID chunk #${this.chunksSent}: ${downsampledSamples.length} samples@16k, maxAmp: ${maxAmplitude.toFixed(4)}`);
        }
      } else {
        console.log(`🎙️ PCM16Processor: FILTERED final chunk (maxAmp: ${maxAmplitude.toFixed(6)} < ${this.silenceThreshold})`);
      }
      
      // Reset buffer
      this.samplesInBuffer = 0;
      this.writeIndex = 0;
      this.readIndex = 0;
    }
    
    // Signal that flushing is complete
    this.port.postMessage({ type: 'flush_complete' });
  }
  
  downsampleTo16k(samples) {
    const sourceSampleRate = sampleRate; // AudioWorklet global
    
    if (sourceSampleRate === this.targetSampleRate) {
      return samples;
    }
    
    const ratio = sourceSampleRate / this.targetSampleRate;
    const outputLength = Math.floor(samples.length / ratio);
    const output = new Float32Array(outputLength);
    
    for (let i = 0; i < outputLength; i++) {
      const sourceIndex = i * ratio;
      const index = Math.floor(sourceIndex);
      const fraction = sourceIndex - index;
      
      if (index + 1 < samples.length) {
        // Linear interpolation
        output[i] = samples[index] * (1 - fraction) + samples[index + 1] * fraction;
      } else {
        output[i] = samples[index] || 0;
      }
    }
    
    return output;
  }
  
  normalizeAudioRMS(float32Array, targetRMS = 0.1) {
    // Calculate RMS (Root Mean Square)
    let rms = 0;
    for (let i = 0; i < float32Array.length; i++) {
      rms += float32Array[i] * float32Array[i];
    }
    rms = Math.sqrt(rms / float32Array.length);
    
    // Skip normalization if RMS is too low (likely silence)
    const MIN_RMS_THRESHOLD = 0.001;
    if (rms < MIN_RMS_THRESHOLD) {
      return float32Array; // Return original if too quiet
    }
    
    // Calculate gain factor with limiting to prevent over-amplification
    const gainFactor = Math.min(targetRMS / rms, 4.0); // Max 4x amplification
    
    // Apply gain with soft limiting
    const normalized = new Float32Array(float32Array.length);
    for (let i = 0; i < float32Array.length; i++) {
      let sample = float32Array[i] * gainFactor;
      
      // Soft limiting to prevent harsh clipping
      if (Math.abs(sample) > 0.8) {
        sample = sample > 0 ? 0.8 + (sample - 0.8) * 0.2 : -0.8 + (sample + 0.8) * 0.2;
      }
      
      // Final hard clamp
      normalized[i] = Math.max(-1, Math.min(1, sample));
    }
    
    return normalized;
  }
  
  float32ToPCM16(float32Array) {
    const pcm16Array = new Int16Array(float32Array.length);
    
    for (let i = 0; i < float32Array.length; i++) {
      // Clamp to [-1, 1] range
      const sample = Math.max(-1, Math.min(1, float32Array[i]));
      
      // Convert to 16-bit signed integer with proper rounding
      if (sample < 0) {
        pcm16Array[i] = Math.round(sample * 32768);
      } else {
        pcm16Array[i] = Math.round(sample * 32767);
      }
    }
    
    // Int16Array is automatically Little Endian
    return pcm16Array.buffer;
  }
  
  normalizeVolume(samples) {
    // Calculate RMS (Root Mean Square) for dynamic volume assessment
    let rms = 0;
    for (let i = 0; i < samples.length; i++) {
      rms += samples[i] * samples[i];
    }
    rms = Math.sqrt(rms / samples.length);
    
    // Target RMS level (adjust this to control output volume)
    const targetRMS = 0.1; // Reasonable level for speech
    
    // Minimum RMS to avoid amplifying pure noise
    const minRMS = 0.0001; // Lower threshold to capture quiet speech
    
    if (rms < minRMS) {
      // Too quiet - likely noise, return original
      return samples;
    }
    
    // Calculate gain factor with limiting
    const gainFactor = Math.min(targetRMS / rms, 8.0); // Max 8x amplification
    
    // Apply gain with soft limiting to prevent distortion
    const normalizedSamples = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      let sample = samples[i] * gainFactor;
      
      // Soft limiting function to prevent harsh clipping
      if (Math.abs(sample) > 0.7) {
        sample = sample > 0 ? 0.7 + (sample - 0.7) * 0.3 : -0.7 + (sample + 0.7) * 0.3;
      }
      
      normalizedSamples[i] = Math.max(-1, Math.min(1, sample));
    }
    
    return normalizedSamples;
  }
  
  // arrayBufferToBase64 removed - btoa not available in AudioWorklet context
  // Base64 encoding now handled in main thread
}

// Register the processor
registerProcessor('pcm16-processor', PCM16Processor);