#include "esp_camera.h"
#include "img_converters.h"
// XIAO ESP32-S3 Sense. Standalone red marker test. No motor commands.
static uint8_t rgb[160*120*3];
static bool ready=false;
void setup(){
  Serial.begin(115200);
  delay(1600);
  camera_config_t c={};
  c.pin_pwdn=-1; c.pin_reset=-1; c.pin_xclk=10;
  c.pin_sccb_sda=40; c.pin_sccb_scl=39;
  c.pin_d0=15; c.pin_d1=17; c.pin_d2=18; c.pin_d3=16;
  c.pin_d4=14; c.pin_d5=12; c.pin_d6=11; c.pin_d7=48;
  c.pin_vsync=38; c.pin_href=47; c.pin_pclk=13;
  c.xclk_freq_hz=20000000; c.ledc_timer=LEDC_TIMER_0; c.ledc_channel=LEDC_CHANNEL_0;
  c.pixel_format=PIXFORMAT_JPEG; c.frame_size=FRAMESIZE_QQVGA;
  c.jpeg_quality=12; c.fb_count=1; c.fb_location=CAMERA_FB_IN_DRAM;
  esp_err_t err=esp_camera_init(&c);
  if(err!=ESP_OK){Serial.printf("Camera failed: %x\n",err);return;}
  ready=true;
}
void loop(){
  if(!ready){delay(1000);return;}
  camera_fb_t *f=esp_camera_fb_get();
  if(!f){Serial.println("Frame failed");delay(300);return;}
  bool ok=f->width==160 && f->height==120 && fmt2rgb888(f->buf,f->len,f->format,rgb);
  esp_camera_fb_return(f);
  if(!ok){Serial.println("Decode failed");delay(300);return;}
  unsigned n=0,sx=0,sy=0;
  // ESP32 camera JPEG converter outputs B,G,R triplets.
  for(unsigned i=0;i<19200;i++){
    int b=rgb[3*i],g=rgb[3*i+1],r=rgb[3*i+2];
    if(r>95 && r>g*1.5 && r>b*1.5){n++;sx+=i%160;sy+=i/160;}
  }
  if(n>=80) Serial.printf("RED x=%u y=%u pixels=%u\n",sx/n,sy/n,n);
  else Serial.println("No red marker");
  delay(150);
}
