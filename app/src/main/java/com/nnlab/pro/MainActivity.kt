package com.nnlab.pro

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import com.nnlab.pro.ui.NnLabApp
import com.nnlab.pro.ui.NnLabTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Lab.init(applicationContext)
        setContent {
            NnLabTheme {
                NnLabApp()
            }
        }
    }
}
