/**
 * Enhanced PCM16 Audio Worklet Processor
 * 
 * Processes audio in real-time, converts to PCM16, and sends chunks
 * with proper validation and Little Endian format compliance.
 */

class EnhancedPCM16Processor extends AudioWorkletProcessor {
  constructor() {
    super();
    
    console.log('🎙️ EnhancedPCM16Processor: Initializing...');
    
    // Configuration
    this.targetSampleRate = 16000;
    this.chunkIntervalMs = 20; // 20ms chunks
    this.samplesPerChunk = Math.floor(this.targetSampleRate * this.chunkIntervalMs / 1000); // 320 samples
    this.silenceThreshold = 0.01; // Amplitude threshold for silence detection
    
    // Ring buffer for accumulating samples
    this.ringBufferSize = this.samplesPerChunk * 8; // Buffer for 8 chunks
    this.ringBuffer = new Float32Array(this.ringBufferSize);
    this.writeIndex = 0;
    this.readIndex = 0;
    this.samplesInBuffer = 0;
    
    // Processing state
    this.isProcessing = false;
    this.lastChunkTime = 0;
    this.processCallCount = 0;
    this.chunksSent = 0;
    this.startTime = 0;
    
    // Timing function
    this.getTime = this.createTimingFunction();
    
    // Listen for commands from main thread
    this.port.onmessage = (event) => {
      const { command } = event.data;
      console.log(`🎙️ EnhancedPCM16Processor: Received command: ${command}`);
      
      switch (command) {
        case 'start':
          this.startProcessing();
          break;
        case 'stop':
          this.stopProcessing();
          break;
        case 'flush':
          this.flushBuffer();
          break;
      }
    };
    
    console.log('✅ EnhancedPCM16Processor: Initialized successfully');
  }

  /**
   * Create timing function for performance measurement
   */
  createTimingFunction() {
    if (typeof globalThis !== 'undefined' && globalThis.performance && globalThis.performance.now) {
      return () => globalThis.performance.now();
    }
    if (typeof performance !== 'undefined' && performance.now) {
      return () => performance.now();
    }
    return () => Date.now();
  }

  /**
   * Start audio processing
   */
  startProcessing() {
    this.isProcessing = true;
    this.startTime = this.getTime();
    this.lastChunkTime = 0;
    this.processCallCount = 0;
    this.chunksSent = 0;
    
    // Reset ring buffer
    this.writeIndex = 0;
    this.readIndex = 0;
    this.samplesInBuffer = 0;
    
    console.log(`🎙️ EnhancedPCM16Processor: Started processing at ${this.startTime.toFixed(3)}ms`);
    this.port.postMessage({ type: 'status', message: 'processing_started' });
  }

  /**
   * Stop audio processing
   */
  stopProcessing() {
    const duration = this.getTime() - this.startTime;
    console.log(`🎙️ EnhancedPCM16Processor: Stopping after ${duration.toFixed(0)}ms - processed ${this.processCallCount} calls, sent ${this.chunksSent} chunks`);
    
    this.isProcessing = false;
    this.flushBuffer();
    
    this.port.postMessage({ type: 'status', message: 'processing_stopped' });
  }

  /**
   * Flush remaining buffer content
   */
  flushBuffer() {
    if (this.samplesInBuffer > 0) {
      console.log(`🎙️ EnhancedPCM16Processor: Flushing ${this.samplesInBuffer} remaining samples`);
      
      // Extract remaining samples
      const extractedSamples = new Float32Array(this.samplesInBuffer);
      for (let i = 0; i < this.samplesInBuffer; i++) {
        extractedSamples[i] = this.ringBuffer[this.readIndex];
        this.readIndex = (this.readIndex + 1) % this.ringBufferSize;
      }
      
      // Check if worth sending (not just silence)
      const maxAmplitude = this.getMaxAmplitude(extractedSamples);
      if (maxAmplitude >= this.silenceThreshold) {
        this.sendAudioChunk(extractedSamples);
      } else {
        console.log(`🔇 EnhancedPCM16Processor: Discarding silent flush chunk (amp: ${maxAmplitude.toFixed(6)})`);
      }
      
      // Reset buffer
      this.samplesInBuffer = 0;
      this.writeIndex = 0;
      this.readIndex = 0;
    }
    
    this.port.postMessage({ type: 'flush_complete' });
  }

  /**
   * Main audio processing callback
   */
  process(inputs, _outputs, _parameters) {
    this.processCallCount++;
    
    // Log every 100 calls for debugging
    if (this.processCallCount % 100 === 1) {
      const elapsed = this.getTime() - this.startTime;
      console.log(`🎙️ EnhancedPCM16Processor: Process call #${this.processCallCount} at ${elapsed.toFixed(0)}ms, processing: ${this.isProcessing}`);
    }
    
    if (!this.isProcessing) {
      return true; // Keep processor alive but don't process
    }
    
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true; // No input data
    }
    
    const inputChannel = input[0]; // Use first channel (mono)
    const currentTime = this.getTime();
    
    // Add samples to ring buffer
    this.addSamplesToBuffer(inputChannel);
    
    // Initialize timing on first call
    if (this.lastChunkTime === 0) {
      this.lastChunkTime = currentTime;
    }
    
    // Check if it's time to send a chunk
    const timeSinceLastChunk = currentTime - this.lastChunkTime;
    if (timeSinceLastChunk >= this.chunkIntervalMs && this.samplesInBuffer >= this.samplesPerChunk) {
      this.processChunk(currentTime);
      this.lastChunkTime = currentTime;
    }
    
    return true;
  }

  /**
   * Add samples to ring buffer
   */
  addSamplesToBuffer(samples) {
    for (let i = 0; i < samples.length; i++) {
      this.ringBuffer[this.writeIndex] = samples[i];
      this.writeIndex = (this.writeIndex + 1) % this.ringBufferSize;
      
      if (this.samplesInBuffer < this.ringBufferSize) {
        this.samplesInBuffer++;
      } else {
        // Buffer overflow - advance read index
        this.readIndex = (this.readIndex + 1) % this.ringBufferSize;
      }
    }
  }

  /**
   * Process accumulated samples into a chunk
   */
  processChunk(currentTime) {
    const samplesToRead = Math.min(this.samplesPerChunk, this.samplesInBuffer);
    const extractedSamples = new Float32Array(samplesToRead);
    
    // Extract samples from ring buffer
    for (let i = 0; i < samplesToRead; i++) {
      extractedSamples[i] = this.ringBuffer[this.readIndex];
      this.readIndex = (this.readIndex + 1) % this.ringBufferSize;
    }
    this.samplesInBuffer -= samplesToRead;
    
    // Check for silence
    const maxAmplitude = this.getMaxAmplitude(extractedSamples);
    if (maxAmplitude < this.silenceThreshold) {
      console.log(`🔇 EnhancedPCM16Processor: Skipping silent chunk (amp: ${maxAmplitude.toFixed(6)} < ${this.silenceThreshold})`);
      return;
    }
    
    // Send valid audio chunk
    this.sendAudioChunk(extractedSamples);
  }

  /**
   * Send audio chunk to main thread
   */
  sendAudioChunk(samples) {
    // Downsample to 16kHz if needed
    const downsampledSamples = this.downsampleTo16k(samples);
    
    // Convert to PCM16 (Little Endian)
    const pcm16Buffer = this.float32ToPCM16(downsampledSamples);
    
    // Validate the conversion
    if (!pcm16Buffer || pcm16Buffer.byteLength === 0) {
      console.error('❌ EnhancedPCM16Processor: Failed to create PCM16 buffer');
      return;
    }
    
    // Verify it's actually 16-bit samples
    const expectedBytes = downsampledSamples.length * 2; // 2 bytes per 16-bit sample
    if (pcm16Buffer.byteLength !== expectedBytes) {
      console.error(`❌ EnhancedPCM16Processor: PCM16 buffer size mismatch - expected ${expectedBytes}, got ${pcm16Buffer.byteLength}`);
      return;
    }
    
    this.chunksSent++;
    
    // Send to main thread (transfer ownership for efficiency)
    this.port.postMessage({
      type: 'audio_chunk',
      pcm16Buffer: pcm16Buffer,
      samples: downsampledSamples.length,
      sampleRate: 16000,
      chunkNumber: this.chunksSent
    }, [pcm16Buffer]);
    
    console.log(`📤 EnhancedPCM16Processor: Sent chunk #${this.chunksSent} - ${downsampledSamples.length} samples, ${pcm16Buffer.byteLength} bytes PCM16`);
  }

  /**
   * Get maximum amplitude in samples
   */
  getMaxAmplitude(samples) {
    let max = 0;
    for (let i = 0; i < samples.length; i++) {
      max = Math.max(max, Math.abs(samples[i]));
    }
    return max;
  }

  /**
   * Downsample to 16kHz using linear interpolation
   */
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

  /**
   * Convert Float32 to PCM16 (Little Endian)
   */
  float32ToPCM16(float32Array) {
    const pcm16Array = new Int16Array(float32Array.length);
    
    for (let i = 0; i < float32Array.length; i++) {
      // Clamp to [-1, 1] range
      const sample = Math.max(-1, Math.min(1, float32Array[i]));
      
      // Convert to 16-bit signed integer
      // Note: Int16Array is automatically Little Endian on most platforms
      pcm16Array[i] = sample < 0 ? sample * 32768 : sample * 32767;
    }
    
    return pcm16Array.buffer;
  }
}

// Register the processor
registerProcessor('enhanced-pcm16-processor', EnhancedPCM16Processor);