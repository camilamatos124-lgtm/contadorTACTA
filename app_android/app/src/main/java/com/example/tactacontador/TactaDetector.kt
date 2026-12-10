package com.example.tactacontador

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import org.tensorflow.lite.Interpreter
import java.io.BufferedReader
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileInputStream
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.zip.ZipFile
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class DeteccaoPonto(
    val box: RectF,
    val classeIdx: Int,
    val nomeCor: String,
    val confianca: Float
)

data class ResultadoTacta(
    val imagemAnotada: Bitmap,
    val contagemPorCor: Map<String, Int>,
    val totalPontos: Int
)

class TactaDetector(context: Context) {

    companion object {
        private const val MODEL_FILE = "best.tflite"
        private const val CONF_THRESHOLD = 0.29f
        private const val IOU_THRESHOLD = 0.45f
        private const val MAX_IMAGE_DIM = 1600

        val CLASSES_PADRAO = listOf("amarelo", "azul", "rosa", "roxo", "verde", "vermelho")

        val CORES_DESENHO = mapOf(
            "amarelo" to Color.rgb(255, 220, 0),
            "yellow" to Color.rgb(255, 220, 0),
            "azul" to Color.rgb(0, 160, 255),
            "blue" to Color.rgb(0, 160, 255),
            "rosa" to Color.rgb(255, 105, 210),
            "pink" to Color.rgb(255, 105, 210),
            "roxo" to Color.rgb(160, 60, 255),
            "purple" to Color.rgb(160, 60, 255),
            "verde" to Color.rgb(50, 215, 75),
            "green" to Color.rgb(50, 215, 75),
            "vermelho" to Color.rgb(255, 55, 55),
            "red" to Color.rgb(255, 55, 55)
        )
    }

    private val interpreter: Interpreter
    private val classesModelo: List<String>
    private val inputSize: Int
    private val isNCHW: Boolean

    init {
        val options = Interpreter.Options().apply {
            setNumThreads(4)
        }
        interpreter = Interpreter(loadModelFile(context, MODEL_FILE), options)
        classesModelo = lerClassesDoModelo(context, MODEL_FILE)

        val inShape = interpreter.getInputTensor(0).shape()
        if (inShape.size == 4 && inShape[1] == 3) {
            // Formato [1, 3, H, W] (NCHW)
            isNCHW = true
            inputSize = inShape[2]
        } else if (inShape.size == 4 && inShape[3] == 3) {
            // Formato [1, H, W, 3] (NHWC)
            isNCHW = false
            inputSize = inShape[1]
        } else {
            isNCHW = false
            inputSize = 800
        }
    }

    private fun loadModelFile(context: Context, filename: String): MappedByteBuffer {
        val afd = context.assets.openFd(filename)
        FileInputStream(afd.fileDescriptor).use { input ->
            return input.channel.map(
                FileChannel.MapMode.READ_ONLY,
                afd.startOffset,
                afd.declaredLength
            )
        }
    }

    private fun lerClassesDoModelo(context: Context, filename: String): List<String> {
        val tempFile = File(context.cacheDir, "temp_meta_model.tflite")
        try {
            context.assets.open(filename).use { input ->
                tempFile.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
            ZipFile(tempFile).use { zip ->
                val entry = zip.entries().asSequence()
                    .firstOrNull { it.name.endsWith("metadata.yaml") }
                if (entry != null) {
                    val lines = BufferedReader(InputStreamReader(zip.getInputStream(entry))).readLines()
                    val idxNames = lines.indexOfFirst { it.trim() == "names:" }
                    if (idxNames >= 0) {
                        val mapClasses = sortedMapOf<Int, String>()
                        for (k in (idxNames + 1) until lines.size) {
                            val line = lines[k]
                            if (!line.startsWith("  ") && !line.startsWith("\t")) break
                            val parts = line.trim().split(":", limit = 2)
                            if (parts.size == 2) {
                                val id = parts[0].trim().toIntOrNull()
                                val nome = parts[1].trim().trim('\'', '"')
                                if (id != null && nome.isNotEmpty()) {
                                    mapClasses[id] = nome
                                }
                            }
                        }
                        if (mapClasses.isNotEmpty()) {
                            return mapClasses.values.toList()
                        }
                    }
                }
            }
        } catch (_: Exception) {
        } finally {
            if (tempFile.exists()) tempFile.delete()
        }
        return CLASSES_PADRAO
    }

    fun carregarBitmapCorrigido(context: Context, uri: Uri): Bitmap? {
        val bytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
            ?: return null

        val orientacao = ExifInterface(ByteArrayInputStream(bytes)).getAttributeInt(
            ExifInterface.TAG_ORIENTATION,
            ExifInterface.ORIENTATION_NORMAL
        )

        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, boundsOpts)

        var sampleSize = 1
        val maiorLado = max(boundsOpts.outWidth, boundsOpts.outHeight)
        while (maiorLado / sampleSize > MAX_IMAGE_DIM) {
            sampleSize *= 2
        }

        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decodificado = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, decodeOpts)
            ?: return null

        val angulo = when (orientacao) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }

        if (angulo == 0f) return decodificado

        val matrix = Matrix().apply { postRotate(angulo) }
        val rotacionado = Bitmap.createBitmap(
            decodificado, 0, 0, decodificado.width, decodificado.height, matrix, true
        )
        if (rotacionado != decodificado) decodificado.recycle()
        return rotacionado
    }

    fun analisarImagem(bitmapOriginal: Bitmap): ResultadoTacta {
        val origW = bitmapOriginal.width
        val origH = bitmapOriginal.height

        // 1. Prepara letterbox mantendo a proporção
        val scale = min(inputSize.toFloat() / origW, inputSize.toFloat() / origH)
        val newW = (origW * scale).roundToInt()
        val newH = (origH * scale).roundToInt()
        val padX = (inputSize - newW) / 2f
        val padY = (inputSize - newH) / 2f

        val resized = Bitmap.createScaledBitmap(bitmapOriginal, newW, newH, true)
        val letterbox = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        val canvasLb = Canvas(letterbox)
        canvasLb.drawColor(Color.rgb(114, 114, 114))
        canvasLb.drawBitmap(resized, padX, padY, null)
        if (resized != bitmapOriginal) resized.recycle()

        // 2. Converte pixels respeitando NCHW [1, 3, H, W] ou NHWC [1, H, W, 3]
        val inTensor = interpreter.getInputTensor(0)
        val inputBuffer = ByteBuffer.allocateDirect(inTensor.numBytes())
            .order(ByteOrder.nativeOrder())

        val pixels = IntArray(inputSize * inputSize)
        letterbox.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        letterbox.recycle()

        if (isNCHW) {
            for (px in pixels) {
                inputBuffer.putFloat(((px shr 16) and 0xFF) / 255f)
            }
            for (px in pixels) {
                inputBuffer.putFloat(((px shr 8) and 0xFF) / 255f)
            }
            for (px in pixels) {
                inputBuffer.putFloat((px and 0xFF) / 255f)
            }
        } else {
            for (px in pixels) {
                inputBuffer.putFloat(((px shr 16) and 0xFF) / 255f)
                inputBuffer.putFloat(((px shr 8) and 0xFF) / 255f)
                inputBuffer.putFloat((px and 0xFF) / 255f)
            }
        }
        inputBuffer.rewind()

        // 3. Executa inferência
        val outShape = interpreter.getOutputTensor(0).shape()
        val dim1 = outShape[1]
        val dim2 = outShape[2]
        val output = Array(1) { Array(dim1) { FloatArray(dim2) } }
        interpreter.run(inputBuffer, output)

        val channelsFirst = dim1 < dim2
        val numChannels = if (channelsFirst) dim1 else dim2
        val numBoxes = if (channelsFirst) dim2 else dim1
        val numClasses = min(classesModelo.size, numChannels - 4)

        val candidatos = mutableListOf<DeteccaoPonto>()
        for (i in 0 until numBoxes) {
            var melhorScore = 0f
            var melhorClasse = 0
            for (c in 0 until numClasses) {
                val score = if (channelsFirst) output[0][4 + c][i] else output[0][i][4 + c]
                if (score > melhorScore) {
                    melhorScore = score
                    melhorClasse = c
                }
            }

            if (melhorScore < CONF_THRESHOLD) continue

            var cx = if (channelsFirst) output[0][0][i] else output[0][i][0]
            var cy = if (channelsFirst) output[0][1][i] else output[0][i][1]
            var w = if (channelsFirst) output[0][2][i] else output[0][i][2]
            var h = if (channelsFirst) output[0][3][i] else output[0][i][3]

            if (cx <= 2f && cy <= 2f && w <= 2f && h <= 2f) {
                cx *= inputSize
                cy *= inputSize
                w *= inputSize
                h *= inputSize
            }

            val x1 = (((cx - w / 2f) - padX) / scale).coerceIn(0f, origW.toFloat())
            val y1 = (((cy - h / 2f) - padY) / scale).coerceIn(0f, origH.toFloat())
            val x2 = (((cx + w / 2f) - padX) / scale).coerceIn(0f, origW.toFloat())
            val y2 = (((cy + h / 2f) - padY) / scale).coerceIn(0f, origH.toFloat())

            if (x2 > x1 && y2 > y1) {
                candidatos.add(
                    DeteccaoPonto(
                        box = RectF(x1, y1, x2, y2),
                        classeIdx = melhorClasse,
                        nomeCor = classesModelo[melhorClasse],
                        confianca = melhorScore
                    )
                )
            }
        }

        // 4. NMS agnóstico de classe
        val finais = aplicarNmsAgnostico(candidatos, IOU_THRESHOLD)

        // 5. Desenha caixas na imagem
        val anotada = bitmapOriginal.copy(Bitmap.Config.ARGB_8888, true)
        val canvasOut = Canvas(anotada)
        val stroke = max(4f, origW / 200f)
        val paintBox = Paint().apply {
            style = Paint.Style.STROKE
            strokeWidth = stroke
            isAntiAlias = true
        }

        val contagem = classesModelo.associateWith { 0 }.toMutableMap()
        for (det in finais) {
            paintBox.color = CORES_DESENHO[det.nomeCor.lowercase()] ?: Color.CYAN
            canvasOut.drawRect(det.box, paintBox)
            contagem[det.nomeCor] = (contagem[det.nomeCor] ?: 0) + 1
        }

        return ResultadoTacta(
            imagemAnotada = anotada,
            contagemPorCor = contagem,
            totalPontos = finais.size
        )
    }

    private fun aplicarNmsAgnostico(
        lista: List<DeteccaoPonto>,
        iouThreshold: Float
    ): List<DeteccaoPonto> {
        val ordenadas = lista.sortedByDescending { it.confianca }
        val selecionadas = mutableListOf<DeteccaoPonto>()

        for (cand in ordenadas) {
            val sobrepoe = selecionadas.any { aceita ->
                calcularIoU(cand.box, aceita.box) > iouThreshold
            }
            if (!sobrepoe) selecionadas.add(cand)
        }
        return selecionadas
    }

    private fun calcularIoU(a: RectF, b: RectF): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)

        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        if (interArea <= 0f) return 0f

        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        return interArea / (areaA + areaB - interArea + 1e-6f)
    }

    fun close() {
        interpreter.close()
    }
}