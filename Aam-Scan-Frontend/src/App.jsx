
import { useState, useRef, useEffect } from 'react'

// Mango images
import alphanso from './assets/alphanso.jpg'
import banganpally from './assets/banganpally.jpg'
import kesar from './assets/kesar.jpg'
import malgoa from './assets/malgoa.jpg'
import malika from './assets/malika.jpg'
import totapuri from './assets/totapuri.jpg'

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

function App() {
  const [image, setImage] = useState(null)
  const [selectedFile, setSelectedFile] = useState(null)
  const [classification, setClassification] = useState(null)
  const [isLoading, setIsLoading] = useState(false)
  const [cameraOpen, setCameraOpen] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [message, setMessage] = useState('')

  const videoRef = useRef(null)
  const streamRef = useRef(null)

  useEffect(() => {
    if (!image?.startsWith('blob:')) return
    return () => URL.revokeObjectURL(image)
  }, [image])

  // Upload mango image
  const handleImageUpload = (event) => {
    const file = event.target.files[0]

    if (file) {
      if (!file.type.startsWith('image/')) {
        setMessage('Please choose a valid image file.')
        return
      }

      setSelectedFile(file)
      setImage(URL.createObjectURL(file))
      setClassification(null)
      setMessage('')
      setCameraError('')
    }
  }

  // Open camera
  const startCamera = async () => {
    try {
      setCameraError('')

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' } },
        audio: false,
      })

      streamRef.current = stream
      setCameraOpen(true)
    } catch {
      setCameraError(
        'Unable to access camera. Please allow camera permission.'
      )
    }
  }

  // Display live camera
  useEffect(() => {
    if (cameraOpen && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current
    }
  }, [cameraOpen])

  // Stop camera
  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }

    setCameraOpen(false)
  }

  // Capture photo
  const capturePhoto = () => {
    const video = videoRef.current

    if (!video || !video.videoWidth) return

    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight

    const context = canvas.getContext('2d')
    if (!context) {
      setMessage('Unable to capture an image from the camera.')
      return
    }

    context.drawImage(video, 0, 0)

    canvas.toBlob((blob) => {
      if (!blob) {
        setMessage('Unable to capture an image from the camera.')
        return
      }

      setSelectedFile(new File([blob], 'camera-capture.jpg', { type: 'image/jpeg' }))
      setImage(URL.createObjectURL(blob))
      setClassification(null)
      setMessage('')
      stopCamera()
    }, 'image/jpeg')
  }

  // Stop camera when component closes
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop())
      }
    }
  }, [])

  const handleClassification = async () => {
    if (!selectedFile) {
      setMessage('Please upload or capture a mango image first.')
      return
    }

    setIsLoading(true)
    setMessage('')
    setClassification(null)

    try {
      const formData = new FormData()
      formData.append('file', selectedFile)

      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const errorBody = await response.json()
        throw new Error(errorBody.detail || `Prediction failed with status ${response.status}.`)
      }

      const result = await response.json()
      if (!Array.isArray(result.predictions)) {
        throw new Error('The backend returned an unexpected prediction response.')
      }
      setClassification(result)
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Prediction failed.')
    } finally {
      setIsLoading(false)
    }
  }

  // Mango variety information
  const varieties = [
    {
      name: 'Alphanso',
      image: alphanso,
      region: 'Maharashtra',
      description:
        'Known for its rich aroma, sweet flavour and attractive golden-orange pulp.',
      feature: 'Popular export variety',
    },
    {
      name: 'Banganpally',
      image: banganpally,
      region: 'Andhra Pradesh',
      description:
        'A large, oval-shaped mango with golden-yellow skin and sweet, firm flesh.',
      feature: 'Large and juicy fruit',
    },
    {
      name: 'Kesar',
      image: kesar,
      region: 'Gujarat',
      description:
        'Famous for its saffron-coloured pulp, pleasant aroma and sweet taste.',
      feature: 'Excellent for pulp and juice',
    },
    {
      name: 'Malgoa',
      image: malgoa,
      region: 'South India',
      description:
        'A large, roundish mango with yellow skin and good fruit quality.',
      feature: 'Late-season variety',
    },
    {
      name: 'Malika',
      image: malika,
      region: 'Developed in India',
      description:
        'A hybrid of Neelum and Dashehari, valued for its sweet, flavourful and fibreless pulp.',
      feature: 'Sweet hybrid variety',
    },
    {
      name: 'Totapuri',
      image: totapuri,
      region: 'South India',
      description:
        'Recognised by its elongated shape and pointed tip. Widely used in food processing.',
      feature: 'Used for pulp and processing',
    },
  ]

  return (
    <div className="min-h-screen bg-[#f7fbf4] text-gray-800">

      {/* Navigation */}
      <nav className="bg-white/95 border-b border-green-100 sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4">

          <a href="#home" className="text-2xl font-extrabold text-green-800">
            🥭 AamScan
          </a>

          <div className="flex flex-wrap gap-5 text-sm font-semibold text-gray-600">
            <a href="#home" className="hover:text-green-700 transition">Home</a>
            <a href="#classify" className="hover:text-green-700 transition">Classify</a>
            <a href="#varieties" className="hover:text-green-700 transition">Mango Varieties</a>
            <a href="#about" className="hover:text-green-700 transition">About</a>
          </div>

        </div>
      </nav>

      <main>

        {/* Hero Section */}
        <section
          id="home"
          className="bg-gradient-to-r from-green-100 via-[#f5fbe9] to-yellow-100"
        >
          <div className="max-w-7xl mx-auto px-6 py-20 md:py-28 grid md:grid-cols-2 gap-10 items-center">

            <div>

              <span className="inline-block bg-green-200 text-green-800 px-5 py-2 rounded-full text-sm font-semibold">
                AI-Based Mango Classification System
              </span>

              <h1 className="text-4xl md:text-6xl font-extrabold text-green-900 mt-7 leading-tight">
                Discover Your
                <span className="block text-yellow-600">
                  Mango Variety
                </span>
              </h1>

              <p className="text-gray-600 text-lg mt-6 leading-relaxed max-w-xl">
                Upload a mango image or capture one using your camera.
                Explore different mango varieties with AamScan.
              </p>

              <a
                href="#classify"
                className="inline-block mt-8 bg-green-700 text-white px-8 py-3 rounded-xl font-semibold hover:bg-green-800 hover:shadow-lg transition"
              >
                Get Started →
              </a>

            </div>

            <div className="flex justify-center items-center">

              <div className="w-64 h-64 md:w-80 md:h-80 rounded-full bg-gradient-to-br from-yellow-200 to-green-200 flex items-center justify-center shadow-inner">
                <span className="text-[130px] md:text-[170px]">
                  🥭
                </span>
              </div>

            </div>

          </div>
        </section>

        {/* Classification Section */}
        <section id="classify" className="max-w-6xl mx-auto px-6 py-16">

          <div className="bg-white rounded-3xl border border-green-100 shadow-sm p-7 md:p-10 text-center">

            <span className="text-green-700 font-semibold text-sm">
              TRY AAMSCAN
            </span>

            <h2 className="text-3xl font-bold text-green-900 mt-2">
              Classify Your Mango
            </h2>

            <p className="text-gray-500 mt-3">
              Choose an image from your device or use your camera.
            </p>

            {/* Upload and Camera */}
            <div className="flex flex-wrap justify-center gap-4 mt-8">

              <label className="cursor-pointer bg-green-700 text-white px-8 py-3 rounded-xl hover:bg-green-800 transition font-semibold">
                📁 Browse Files

                <input
                  type="file"
                  accept="image/*"
                  onChange={handleImageUpload}
                  className="hidden"
                />
              </label>

              {!cameraOpen && (
                <button
                  onClick={startCamera}
                  className="bg-yellow-400 text-green-900 px-8 py-3 rounded-xl hover:bg-yellow-500 transition font-semibold"
                >
                  📷 Open Camera
                </button>
              )}

            </div>

            {/* Camera Error */}
            {cameraError && (
              <p className="text-red-600 mt-5">{cameraError}</p>
            )}

            {/* Live Camera */}
            {cameraOpen && (
              <div className="mt-8">

                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  className="mx-auto w-full max-w-md rounded-2xl shadow-sm"
                />

                <div className="flex justify-center gap-3 mt-5">

                  <button
                    onClick={capturePhoto}
                    className="bg-green-700 text-white px-6 py-3 rounded-xl hover:bg-green-800"
                  >
                    Capture Photo
                  </button>

                  <button
                    onClick={stopCamera}
                    className="bg-gray-500 text-white px-6 py-3 rounded-xl hover:bg-gray-600"
                  >
                    Close Camera
                  </button>

                </div>

              </div>
            )}

            {/* Image Preview */}
            {image && (
              <div className="mt-8">

                <h3 className="text-lg font-semibold text-gray-700 mb-4">
                  Image Preview
                </h3>

                <img
                  src={image}
                  alt="Selected mango"
                  className="mx-auto max-h-72 rounded-2xl shadow-sm"
                />

              </div>
            )}

            {/* Classify Button */}
            <button
              onClick={handleClassification}
              disabled={isLoading || !selectedFile}
              className="mt-8 bg-green-700 text-white px-10 py-3 rounded-xl font-semibold hover:bg-green-800 transition"
            >
              {isLoading ? 'Classifying…' : 'Classify Mango'}
            </button>

            {message && (
              <p role="alert" className="mt-5 text-red-600 font-medium">
                {message}
              </p>
            )}

            {classification && (
              <div className="mt-8 rounded-2xl bg-green-50 p-6 text-left">
                <h3 className="text-xl font-bold text-green-900">Prediction Results</h3>
                {!classification.detected || classification.predictions.length === 0 ? (
                  <p className="mt-3 text-gray-700">
                    No mango detected. Try a clear, well-lit image with the mango in view.
                  </p>
                ) : (
                  <ol className="mt-4 space-y-3">
                    {classification.predictions.map((prediction, index) => (
                      <li
                        key={`${prediction.variety}-${index}`}
                        className="flex justify-between gap-4 rounded-xl bg-white px-4 py-3"
                      >
                        <span className="font-semibold text-green-900">
                          {index + 1}. {prediction.variety}
                        </span>
                        <span className="text-gray-700">
                          {(prediction.confidence * 100).toFixed(1)}%
                        </span>
                      </li>
                    ))}
                  </ol>
                )}
                {classification.annotated_image && (
                  <img
                    src={classification.annotated_image}
                    alt="Mango detection result"
                    className="mx-auto mt-5 max-h-72 rounded-xl"
                  />
                )}
              </div>
            )}

          </div>

        </section>

        {/* Mango Varieties */}
        <section id="varieties" className="py-16 px-6">

          <div className="max-w-7xl mx-auto">

            <div className="text-center mb-12">

              <span className="inline-block bg-green-100 text-green-700 px-5 py-2 rounded-full text-sm font-semibold">
                EXPLORE OUR COLLECTION
              </span>

              <h2 className="text-3xl md:text-4xl font-extrabold text-green-900 mt-4">
                Know Your Mango
              </h2>

              <p className="text-gray-500 mt-3">
                Discover the unique characteristics of six mango varieties.
              </p>

            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">

              {varieties.map((variety) => (

                <div
                  key={variety.name}
                  className="bg-white border border-green-100 rounded-2xl p-5 shadow-sm hover:shadow-xl hover:-translate-y-1 transition duration-300"
                >

                  {/* Mango Image */}
                  <div className="w-full h-44 bg-green-50 rounded-xl flex items-center justify-center overflow-hidden">

                    <img
                      src={variety.image}
                      alt={variety.name}
                      className="max-h-full max-w-full object-contain rounded-xl"
                    />

                  </div>

                  {/* Mango Name */}
                  <h3 className="text-xl font-bold text-green-900 mt-5">
                    {variety.name}
                  </h3>

                  {/* Region */}
                  <p className="text-green-700 text-sm font-semibold mt-2">
                    📍 {variety.region}
                  </p>

                  {/* Description */}
                  <p className="text-gray-600 text-sm leading-relaxed mt-3 min-h-16">
                    {variety.description}
                  </p>

                  {/* Special Feature */}
                  <div className="mt-4 inline-block bg-yellow-50 text-yellow-800 text-xs font-semibold px-3 py-2 rounded-full">
                    {variety.feature}
                  </div>

                </div>

              ))}

            </div>

          </div>

        </section>

        {/* About Section */}
        <section id="about" className="px-6 py-16">

          <div className="max-w-7xl mx-auto bg-gradient-to-r from-green-100 to-yellow-50 rounded-3xl p-8 md:p-14">

            <div className="grid md:grid-cols-2 gap-8 items-center">

              <div>

                <span className="text-green-700 font-semibold text-sm">
                  ABOUT OUR PROJECT
                </span>

                <h2 className="text-3xl md:text-4xl font-bold text-green-900 mt-3">
                  About AamScan
                </h2>

                <p className="text-gray-700 leading-relaxed mt-5">
                  AamScan is an AI-based mango classification project
                  designed to identify mango varieties using digital images.
                  It aims to make mango identification simple and accessible
                  through image classification technology.
                </p>

              </div>

              <div className="text-center">

                <div className="inline-flex items-center justify-center w-44 h-44 rounded-full bg-white shadow-sm">
                  <span className="text-8xl">🌱</span>
                </div>

              </div>

            </div>

          </div>

        </section>

      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-green-100 py-8">

        <div className="max-w-7xl mx-auto px-6 flex flex-col md:flex-row justify-between items-center gap-3">

          <p className="text-green-800 font-bold text-lg">
            🥭 AamScan
            <span className="text-gray-500 text-sm font-normal">
              {' '}| AI-Based Mango Classification System
            </span>
          </p>

          <p className="text-gray-400 text-sm">
            Academic Project
          </p>

        </div>

      </footer>

    </div>
  )
}

export default App
