package com.example.tactacontador

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : ComponentActivity() {
    private lateinit var detector: TactaDetector

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        detector = TactaDetector(this)

        setContent {
            MaterialTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    TelaContadorTacta(detector)
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::detector.isInitialized) detector.close()
    }
}

@Composable
fun TelaContadorTacta(detector: TactaDetector) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var resultado by remember { mutableStateOf<ResultadoTacta?>(null) }
    var processando by remember { mutableStateOf(false) }
    var fotoTempUri by remember { mutableStateOf<Uri?>(null) }

    fun processarUri(uri: Uri) {
        scope.launch {
            processando = true
            try {
                val res = withContext(Dispatchers.Default) {
                    val bmp = detector.carregarBitmapCorrigido(context, uri)
                    bmp?.let { detector.analisarImagem(it) }
                }
                resultado = res
            } catch (e: Throwable) {
                Toast.makeText(
                    context,
                    "Erro ao processar: ${e.message}",
                    Toast.LENGTH_LONG
                ).show()
            } finally {
                processando = false
            }
        }
    }

    val galeriaLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) processarUri(uri)
    }

    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicture()
    ) { sucesso ->
        val uri = fotoTempUri
        if (sucesso && uri != null) processarUri(uri)
    }

    fun abrirCamera() {
        val uri = criarUriFotoTemporaria(context)
        fotoTempUri = uri
        cameraLauncher.launch(uri)
    }

    val permissaoCameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { concedida ->
        if (concedida) {
            abrirCamera()
        } else {
            Toast.makeText(context, "Permissão de câmera necessária.", Toast.LENGTH_SHORT).show()
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(16.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Text(
            text = "Contador TACTA",
            fontSize = 24.sp,
            fontWeight = FontWeight.Bold
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Button(
                onClick = {
                    val temPermissao = ContextCompat.checkSelfPermission(
                        context, Manifest.permission.CAMERA
                    ) == PackageManager.PERMISSION_GRANTED
                    if (temPermissao) abrirCamera()
                    else permissaoCameraLauncher.launch(Manifest.permission.CAMERA)
                },
                modifier = Modifier.weight(1f)
            ) {
                Text("Tirar Foto")
            }

            OutlinedButton(
                onClick = { galeriaLauncher.launch("image/*") },
                modifier = Modifier.weight(1f)
            ) {
                Text("Galeria")
            }
        }

        if (processando) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(220.dp),
                contentAlignment = Alignment.Center
            ) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    CircularProgressIndicator()
                    Spacer(Modifier.height(8.dp))
                    Text("Contando pontos com YOLOv8...")
                }
            }
        } else if (resultado != null) {
            val res = resultado!!

            Card(
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Image(
                    bitmap = res.imagemAnotada.asImageBitmap(),
                    contentDescription = "Cartas analisadas",
                    contentScale = ContentScale.FillWidth,
                    modifier = Modifier.fillMaxWidth()
                )
            }

            Card(
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    val maxPontos = res.contagemPorCor.values.maxOrNull() ?: 0
                    val vencedores = res.contagemPorCor
                        .filterValues { it == maxPontos && it > 0 }
                        .keys
                        .map { it.replaceFirstChar(Char::uppercase) }

                    val textoVencedor = when {
                        vencedores.isEmpty() -> "Nenhum ponto detectado"
                        vencedores.size == 1 -> "Vencedor: ${vencedores.first()} ($maxPontos pts)"
                        else -> "Empate: ${vencedores.joinToString(" e ")} ($maxPontos pts)"
                    }

                    Text(
                        text = textoVencedor,
                        fontSize = 18.sp,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.primary
                    )

                    Text(
                        text = "Total detectado: ${res.totalPontos} pontos",
                        fontSize = 14.sp
                    )

                    HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))

                    val coresOrdenadas = res.contagemPorCor.entries.sortedByDescending { it.value }
                    for ((cor, qtd) in coresOrdenadas) {
                        val corUi = Color(TactaDetector.CORES_DESENHO[cor] ?: android.graphics.Color.GRAY)
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Box(
                                    modifier = Modifier
                                        .size(14.dp)
                                        .clip(CircleShape)
                                        .background(corUi)
                                )
                                Spacer(Modifier.width(10.dp))
                                Text(
                                    text = cor.replaceFirstChar(Char::uppercase),
                                    fontSize = 16.sp
                                )
                            }
                            Text(
                                text = "$qtd",
                                fontSize = 16.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }
                }
            }
        } else {
            Card(
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    text = "Tire uma foto da mesa de TACTA ou escolha uma imagem da galeria para contar os pontos automaticamente.",
                    modifier = Modifier.padding(20.dp),
                    fontSize = 15.sp
                )
            }
        }
    }
}

private fun criarUriFotoTemporaria(context: Context): Uri {
    val arquivo = File(context.cacheDir, "foto_tacta_${System.currentTimeMillis()}.jpg")
    return FileProvider.getUriForFile(
        context,
        "${context.packageName}.fileprovider",
        arquivo
    )
}